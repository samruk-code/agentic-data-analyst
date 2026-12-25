-- Synthetic data for the tables of 04_extended_schema.sql. As in 02_seed.sql, every value comes
-- from a hash of its row key, so each rebuild is identical.

BEGIN;

-- Uniform number in [0, 1) for a key.
CREATE FUNCTION pg_temp.u(key text) RETURNS double precision
LANGUAGE sql IMMUTABLE AS
$$ SELECT ('x' || substr(md5(key), 1, 8))::bit(32)::bigint / 4294967296.0 $$;

-- One element of a list, chosen by a key.
CREATE FUNCTION pg_temp.pick(key text, choices text[]) RETURNS text
LANGUAGE sql IMMUTABLE AS
$$ SELECT choices[1 + floor(pg_temp.u(key) * cardinality(choices))::int] $$;

INSERT INTO warehouses VALUES
    (1, 'Columbus Hub', 1, 60000), (2, 'Rotterdam Hub', 2, 50000), (3, 'Singapore Hub', 3, 40000),
    (4, 'Sao Paulo Depot', 4, 20000), (5, 'Dubai Depot', 5, 15000), (6, 'Reno Depot', 1, 25000);

INSERT INTO inventory_levels
SELECT warehouse_id, product_id,
       floor(pg_temp.u('stock' || warehouse_id || '-' || product_id) * 300)::int,
       20 + floor(pg_temp.u('reorder' || product_id) * 40)::int
FROM warehouses CROSS JOIN products;

INSERT INTO stock_movements
SELECT n, 1 + floor(pg_temp.u('mw' || n) * 6)::int, 1 + floor(pg_temp.u('mp' || n) * 100)::int,
       date '2024-01-01' + floor(pg_temp.u('mt' || n) * 1096)::int,
       (CASE WHEN r.reason = 'receipt' OR (r.reason = 'transfer' AND pg_temp.u('ms' || n) < 0.5)
             THEN 1 ELSE -1 END) * (1 + floor(pg_temp.u('mq' || n) * 50)::int),
       r.reason
FROM generate_series(1, 3000) AS n
CROSS JOIN LATERAL (SELECT pg_temp.pick('mr' || n,
    ARRAY['receipt', 'sale', 'sale', 'transfer', 'write_off']) AS reason) AS r;

INSERT INTO suppliers
SELECT n, s.name, pg_temp.pick('country' || n, ARRAY['China', 'Germany', 'Vietnam', 'Mexico', 'Poland']),
       round((2.5 + 2.5 * pg_temp.u('rating' || n))::numeric, 1)
FROM unnest(ARRAY['Acme Components', 'Baltic Woodworks', 'Cobalt Electronics', 'Delta Paper',
    'Evergreen Outdoor', 'Fuji Plastics', 'Granite Metals', 'Harbor Textiles', 'Indigo Homeware',
    'Juniper Trading', 'Keystone Supply', 'Lotus Manufacturing']) WITH ORDINALITY AS s (name, n);

INSERT INTO product_suppliers
SELECT p.product_id, 1 + (p.product_id * 5 + k * 7) % 12,
       5 + floor(pg_temp.u('lead' || p.product_id || '-' || k) * 40)::int,
       round(p.unit_cost * (0.9 + 0.2 * pg_temp.u('quote' || p.product_id || '-' || k))::numeric, 2)
FROM products AS p CROSS JOIN generate_series(0, 1) AS k;

INSERT INTO purchase_orders
SELECT n, 1 + floor(pg_temp.u('ps' || n) * 12)::int, 1 + floor(pg_temp.u('pw' || n) * 6)::int,
       d.placed, d.placed + 21,
       CASE WHEN d.received <= date '2026-12-31' THEN d.received END
FROM generate_series(1, 600) AS n
CROSS JOIN LATERAL (
    SELECT placed, placed + 12 + floor(pg_temp.u('pr' || n) * 16)::int AS received
    FROM (SELECT date '2024-01-01' + (n * 1.82)::int AS placed) AS x
) AS d;

INSERT INTO purchase_order_lines
SELECT po_id, line_no, product_id, 10 + floor(pg_temp.u('plq' || po_id || '-' || line_no) * 90)::int,
       unit_cost
FROM purchase_orders
CROSS JOIN generate_series(1, 3) AS line_no
JOIN products ON product_id = 1 + (po_id * 13 + line_no * 29) % 100;

INSERT INTO carriers VALUES
    (1, 'SwiftShip', 'ground'), (2, 'AeroPost', 'air'), (3, 'BlueFreight', 'sea'), (4, 'ParcelOne', 'ground');

INSERT INTO shipments
SELECT row_number() OVER (ORDER BY order_id), order_id, 1 + floor(pg_temp.u('sc' || order_id) * 4)::int,
       1 + floor(pg_temp.u('sw' || order_id) * 6)::int, s.shipped, s.shipped::date + 6,
       CASE WHEN s.delivered < timestamp '2027-01-01' THEN s.delivered END,
       round((4 + 30 * pg_temp.u('sf' || order_id))::numeric, 2)
FROM orders
CROSS JOIN LATERAL (
    SELECT ordered_at + interval '1 day' * (0.2 + pg_temp.u('s1' || order_id)) AS shipped,
           ordered_at + interval '1 day' * (2.5 + 6 * pg_temp.u('s2' || order_id)) AS delivered
) AS s
WHERE status <> 'cancelled' AND s.shipped < timestamp '2027-01-01';

INSERT INTO payments
SELECT row_number() OVER (ORDER BY o.order_id), o.order_id,
       pg_temp.pick('pm' || o.order_id, ARRAY['card', 'card', 'card', 'paypal', 'paypal', 'bank_transfer', 'gift_card']),
       t.total, o.ordered_at
FROM orders AS o
JOIN (SELECT order_id, round(sum(quantity * unit_price * (1 - discount)), 2) AS total
      FROM order_items GROUP BY order_id) AS t USING (order_id)
WHERE o.status <> 'cancelled';

INSERT INTO return_requests
SELECT row_number() OVER (ORDER BY order_id), order_id, ordered_at + interval '9 days',
       pg_temp.pick('rr' || order_id, ARRAY['damaged', 'wrong item', 'no longer needed', 'not as described'])
FROM orders WHERE status = 'returned' AND ordered_at < timestamp '2026-12-20';

INSERT INTO refunds
SELECT row_number() OVER (ORDER BY return_id), return_id, amount, requested_at + interval '3 days'
FROM return_requests JOIN payments USING (order_id)
WHERE requested_at < timestamp '2026-12-28';

INSERT INTO gift_cards
SELECT n, customer_id, created_at + 30, v.value, round(v.value * pg_temp.u('gb' || n)::numeric, 2)
FROM generate_series(1, 300) AS n
JOIN customers ON customer_id = n * 6
CROSS JOIN LATERAL (SELECT pg_temp.pick('gv' || n, ARRAY['25', '50', '100'])::numeric AS value) AS v;

INSERT INTO campaigns
SELECT row_number() OVER (ORDER BY y, s.ord), s.name || ' ' || y, s.channel, make_date(y, s.month, 1),
       make_date(y, s.month, 1) + 55
FROM generate_series(2024, 2026) AS y
CROSS JOIN (VALUES (1, 'New Year', 'search', 1), (2, 'Spring Refresh', 'social', 3),
                   (3, 'Summer Outdoor', 'video', 6), (4, 'Back to Work', 'email', 8),
                   (5, 'Holiday', 'social', 11)) AS s (ord, name, channel, month);

INSERT INTO campaign_spend
SELECT campaign_id, day::date, round((400 + 1600 * pg_temp.u(k))::numeric, 2), i.shown,
       floor(i.shown * (0.01 + 0.03 * pg_temp.u('ck' || k)))::int
FROM campaigns
CROSS JOIN LATERAL generate_series(starts_on::timestamp, ends_on::timestamp, interval '7 days') AS day
CROSS JOIN LATERAL (SELECT 'cs' || campaign_id || day::date AS k) AS key
CROSS JOIN LATERAL (SELECT 20000 + floor(80000 * pg_temp.u('im' || k))::int AS shown) AS i;

INSERT INTO promo_codes
SELECT upper(left(replace(name, ' ', ''), 6)) || right(name, 2) || '-' || p, campaign_id, p, 500,
       floor(500 * pg_temp.u('pc' || campaign_id || '-' || p))::int
FROM campaigns CROSS JOIN unnest(ARRAY[10, 20]) AS p;

INSERT INTO email_sends
SELECT row_number() OVER (ORDER BY campaign_id, customer_id), campaign_id, customer_id,
       starts_on + interval '9 hours', o.opened, o.opened AND pg_temp.u('ec' || campaign_id || '-' || customer_id) < 0.2
FROM campaigns
JOIN customers ON created_at < starts_on AND (customer_id + campaign_id) % 5 = 0
CROSS JOIN LATERAL (SELECT pg_temp.u('eo' || campaign_id || '-' || customer_id) < 0.35 AS opened) AS o;

INSERT INTO departments VALUES
    (1, 'Sales', 1800000), (2, 'Marketing', 1200000), (3, 'Customer Support', 900000),
    (4, 'Operations', 2100000), (5, 'Engineering', 2600000), (6, 'Finance', 700000);

INSERT INTO employees
SELECT n,
       pg_temp.pick('ef' || n, ARRAY['Ada', 'Bruno', 'Celia', 'Derek', 'Esme', 'Felix', 'Gita', 'Hugo'])
           || ' ' || pg_temp.pick('el' || n, ARRAY['Ahmed', 'Berg', 'Cruz', 'Doyle', 'Endo', 'Flores', 'Gupta', 'Hansen']),
       1 + (n - 1) % 6, CASE WHEN n > 6 THEN 1 + (n - 1) % 6 END,
       CASE WHEN n <= 6 THEN 'Head of Department' ELSE pg_temp.pick('ej' || n, ARRAY['Associate', 'Specialist', 'Senior Specialist']) END,
       h.hired,
       CASE WHEN n > 6 AND pg_temp.u('ex' || n) < 0.15 THEN h.hired + 400 END,
       round(((CASE WHEN n <= 6 THEN 120000 ELSE 45000 END) + 45000 * pg_temp.u('es' || n))::numeric, -2)
FROM generate_series(1, 120) AS n
CROSS JOIN LATERAL (SELECT date '2020-01-01' + floor(pg_temp.u('eh' || n) * 2000)::int AS hired) AS h;

INSERT INTO support_tickets
SELECT n, customer_id, 9 + 6 * floor(pg_temp.u('ta' || n) * 19)::int,
       pg_temp.pick('tt' || n, ARRAY['delivery', 'billing', 'product defect', 'account', 'returns']),
       pg_temp.pick('tp' || n, ARRAY['low', 'normal', 'normal', 'urgent']), o.opened,
       CASE WHEN r.resolved < timestamp '2027-01-01' THEN r.resolved END
FROM generate_series(1, 2500) AS n
JOIN customers ON customer_id = 1 + floor(pg_temp.u('tc' || n) * 2000)::int
CROSS JOIN LATERAL (SELECT date_trunc('second', timestamp '2024-01-01'
    + pg_temp.u('to' || n) * interval '1095 days') AS opened) AS o
CROSS JOIN LATERAL (SELECT date_trunc('second', o.opened
    + pg_temp.u('tr' || n) * interval '96 hours') AS resolved) AS r
WHERE o.opened >= created_at;

INSERT INTO csat_responses
SELECT ticket_id, 1 + floor(5 * sqrt(pg_temp.u('cs' || ticket_id)))::int, resolved_at + interval '2 hours'
FROM support_tickets WHERE resolved_at IS NOT NULL AND pg_temp.u('cr' || ticket_id) < 0.4;

INSERT INTO product_reviews
SELECT row_number() OVER (ORDER BY order_id, product_id), product_id, customer_id,
       1 + floor(5 * sqrt(pg_temp.u('rs' || order_id || '-' || product_id)))::int, ordered_at::date + 10
FROM orders JOIN order_items USING (order_id)
WHERE status = 'completed' AND ordered_at < timestamp '2026-12-20'
  AND pg_temp.u('rv' || order_id || '-' || product_id) < 0.08;

-- Visits that ended in an order, then visits that did not.
INSERT INTO web_sessions
SELECT row_number() OVER (ORDER BY started_at, k), customer_id, started_at,
       pg_temp.pick('wd' || k, ARRAY['mobile', 'mobile', 'desktop', 'tablet']),
       pg_temp.pick('ws' || k, ARRAY['organic', 'paid_search', 'social', 'email', 'direct']), order_id
FROM (
    SELECT 'o' || order_id AS k, customer_id, ordered_at - interval '12 minutes' AS started_at, order_id
    FROM orders WHERE order_id % 4 = 0
    UNION ALL
    SELECT 'v' || n, NULL, date_trunc('second', timestamp '2024-01-01'
               + pg_temp.u('wt' || n) * interval '1095 days'), NULL
    FROM generate_series(1, 12000) AS n
) AS visit;

INSERT INTO evt_log
SELECT row_number() OVER (ORDER BY session_id, step), session_id, started_at + step * interval '2 minutes',
       e.typ,
       CASE WHEN e.typ IN ('view', 'add_to_cart')
            THEN 1 + floor(pg_temp.u('ep' || session_id || '-' || step) * 100)::int END
FROM web_sessions
CROSS JOIN LATERAL unnest(CASE WHEN order_id IS NOT NULL THEN ARRAY['view', 'add_to_cart', 'checkout']
    WHEN pg_temp.u('ea' || session_id) < 0.2 THEN ARRAY['search', 'view', 'add_to_cart']
    ELSE ARRAY['view'] END) WITH ORDINALITY AS e (typ, step);

INSERT INTO gl_accts VALUES
    (4000, 'Product sales', 'REV'), (5000, 'Cost of goods', 'COGS'), (6000, 'Payroll', 'OPEX'),
    (6100, 'Advertising', 'OPEX'), (6200, 'Rent', 'OPEX'), (6300, 'Software', 'OPEX');

INSERT INTO gl_txn
SELECT row_number() OVER (ORDER BY post_dt, acct_no, department_id), acct_no, department_id, post_dt, amt
FROM (
    SELECT 4000 AS acct_no, NULL::integer AS department_id,
           (date_trunc('month', ordered_at) + interval '1 month - 1 day')::date AS post_dt,
           round(sum(quantity * unit_price * (1 - discount)), 2) AS amt
    FROM orders JOIN order_items USING (order_id) WHERE status = 'completed' GROUP BY 3
    UNION ALL
    SELECT 5000, NULL, (date_trunc('month', ordered_at) + interval '1 month - 1 day')::date,
           round(sum(quantity * unit_cost), 2)
    FROM orders JOIN order_items AS i USING (order_id) JOIN products USING (product_id)
    WHERE status = 'completed' GROUP BY 3
    UNION ALL
    SELECT a.acct_no, d.department_id, (m + interval '1 month - 1 day')::date,
           round((d.annual_budget / 12 * a.share * (0.9 + 0.2 * pg_temp.u('gl' || a.acct_no || '-' || d.department_id || m::date))::numeric), 2)
    FROM departments AS d
    CROSS JOIN (VALUES (6000, 0.6), (6100, 0.1), (6200, 0.15), (6300, 0.1)) AS a (acct_no, share)
    CROSS JOIN generate_series(timestamp '2024-01-01', timestamp '2026-12-01', interval '1 month') AS m
) AS posting;

INSERT INTO sales_targets
SELECT region_id, q::date, round((r.revenue * (0.9 + 0.25 * pg_temp.u('st' || region_id || q::date)))::numeric, -3)
FROM (
    SELECT c.region_id, date_trunc('quarter', o.ordered_at) AS q,
           sum(i.quantity * i.unit_price * (1 - i.discount)) AS revenue
    FROM orders AS o JOIN order_items AS i USING (order_id) JOIN customers AS c USING (customer_id)
    WHERE o.status = 'completed' GROUP BY 1, 2
) AS r;

COMMIT;

ANALYZE;
