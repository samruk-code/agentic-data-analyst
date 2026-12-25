-- Synthetic data for three full calendar years, 2024-2026.
-- Every value is derived from a hash of its row key rather than random(),
-- so each rebuild produces identical data and expected answers stay valid.

-- Uniform number in [0, 1) for a key.
CREATE FUNCTION pg_temp.u(key text) RETURNS double precision
LANGUAGE sql IMMUTABLE AS
$$ SELECT ('x' || substr(md5(key), 1, 8))::bit(32)::bigint / 4294967296.0 $$;

INSERT INTO regions VALUES
    (1, 'North America'), (2, 'Europe'), (3, 'Asia Pacific'), (4, 'Latin America'),
    (5, 'Middle East & Africa');

INSERT INTO products
SELECT row_number() OVER (ORDER BY c.ord, t.ord, i.ord),
       t.tier || ' ' || i.item,
       c.category,
       p.price,
       round(p.price * (0.45 + 0.25 * pg_temp.u('cost' || t.tier || i.item))::numeric, 2)
FROM (VALUES
        (1, 'Electronics', ARRAY['Headphones', 'Keyboard', 'Monitor', 'Webcam', 'Speaker'], 120),
        (2, 'Furniture', ARRAY['Desk', 'Office Chair', 'Bookshelf', 'Filing Cabinet', 'Lamp'], 180),
        (3, 'Office Supplies', ARRAY['Notebook Set', 'Pen Pack', 'Stapler', 'Paper Case', 'Whiteboard'], 18),
        (4, 'Kitchen', ARRAY['Coffee Maker', 'Kettle', 'Blender', 'Mug Set', 'Toaster'], 55),
        (5, 'Outdoor', ARRAY['Backpack', 'Tent', 'Water Bottle', 'Sleeping Bag', 'Camp Stove'], 75)
     ) AS c (ord, category, items, base)
CROSS JOIN (VALUES (1, 'Basic', 0.6), (2, 'Classic', 1.0), (3, 'Pro', 1.7), (4, 'Premium', 2.6))
    AS t (ord, tier, factor)
CROSS JOIN LATERAL unnest(c.items) WITH ORDINALITY AS i (item, ord)
CROSS JOIN LATERAL (
    SELECT round((c.base * t.factor * (0.6 + 0.8 * pg_temp.u('price' || i.item)))::numeric, 2) AS price
) AS p;

INSERT INTO customers
SELECT n,
       f.name || ' ' || l.name,
       lower(f.name || '.' || l.name) || n || '@example.com',
       CASE WHEN pg_temp.u('segment' || n) < 0.70 THEN 'consumer'
            WHEN pg_temp.u('segment' || n) < 0.92 THEN 'small_business'
            ELSE 'enterprise' END,
       CASE WHEN pg_temp.u('region' || n) < 0.38 THEN 1
            WHEN pg_temp.u('region' || n) < 0.66 THEN 2
            WHEN pg_temp.u('region' || n) < 0.86 THEN 3
            WHEN pg_temp.u('region' || n) < 0.95 THEN 4
            ELSE 5 END,
       date '2023-01-01' + floor(pg_temp.u('signup' || n) * 1300)::int
FROM generate_series(1, 2000) AS n
CROSS JOIN LATERAL (SELECT (ARRAY['Ana', 'Ben', 'Chloe', 'Dmitri', 'Elena', 'Farid', 'Grace', 'Hiro',
    'Ines', 'Jonas', 'Kavya', 'Liam', 'Mei', 'Noah', 'Olivia', 'Pedro', 'Quinn', 'Rosa', 'Samir', 'Tara'
    ])[1 + floor(pg_temp.u('first' || n) * 20)::int] AS name) AS f
CROSS JOIN LATERAL (SELECT (ARRAY['Adams', 'Brown', 'Costa', 'Dubois', 'Evans', 'Fischer', 'Garcia',
    'Haddad', 'Ito', 'Jensen', 'Khan', 'Lopez', 'Muller', 'Novak', 'Okafor', 'Patel', 'Rossi', 'Silva',
    'Tanaka', 'Weber'])[1 + floor(pg_temp.u('last' || n) * 20)::int] AS name) AS l;

-- 24,000 candidate orders. Those placed before the customer signed up, and some
-- outside the November-December peak, are dropped. That gives the data growth and
-- seasonality to find. Order IDs then follow time order.
INSERT INTO orders
SELECT row_number() OVER (ORDER BY ordered_at, n),
       customer_id,
       ordered_at,
       CASE WHEN pg_temp.u('status' || n) < 0.90 THEN 'completed'
            WHEN pg_temp.u('status' || n) < 0.96 THEN 'cancelled'
            ELSE 'returned' END
FROM (
    SELECT n,
           1 + floor(pg_temp.u('customer' || n) * 2000)::int AS customer_id,
           date_trunc('second', timestamp '2024-01-01'
               + pg_temp.u('time' || n) * (timestamp '2027-01-01' - timestamp '2024-01-01')) AS ordered_at
    FROM generate_series(1, 24000) AS n
) AS candidate
JOIN customers USING (customer_id)
WHERE ordered_at >= created_at
  AND (extract(month FROM ordered_at) >= 11 OR pg_temp.u('season' || n) < 0.75);

-- One to four different products per order. Enterprise customers buy in larger quantities.
-- Prices rise 4% a year towards the current list price.
INSERT INTO order_items
SELECT order_id,
       row_number() OVER (PARTITION BY order_id ORDER BY first_line),
       product_id,
       1 + floor(pg_temp.u('qty' || order_id || '-' || first_line)
           * CASE segment WHEN 'enterprise' THEN 20 WHEN 'small_business' THEN 8 ELSE 3 END)::int,
       round(p.unit_price / 1.04 ^ (2026 - extract(year FROM ordered_at)), 2),
       CASE WHEN pg_temp.u('disc' || order_id || '-' || first_line) < 0.70 THEN 0
            WHEN pg_temp.u('disc' || order_id || '-' || first_line) < 0.90 THEN 0.10
            ELSE 0.20 END
FROM (
    -- Squaring skews sales towards some products. A repeated product collapses into one line.
    SELECT o.order_id, o.ordered_at, c.segment, min(line) AS first_line,
           1 + (floor(100 * pg_temp.u('product' || o.order_id || '-' || line) ^ 2)::int * 37) % 100
               AS product_id
    FROM orders AS o
    JOIN customers AS c USING (customer_id)
    CROSS JOIN LATERAL generate_series(1, 1 + floor(pg_temp.u('lines' || o.order_id) * 4)::int) AS line
    GROUP BY 1, 2, 3, 5
) AS picked
JOIN products AS p USING (product_id);

ANALYZE;
