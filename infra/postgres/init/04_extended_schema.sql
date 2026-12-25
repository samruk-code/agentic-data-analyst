-- The rest of the shop: inventory, purchasing, shipping, payments, returns, marketing, support,
-- web analytics, HR, and finance. It makes finding the right table a real problem: some tables
-- have confusable names, and some have cryptic ones.
-- To add it to a database that was created earlier, see "Demo dataset" in README.md.

\getenv reader POSTGRES_READER_USER

BEGIN;

-- Inventory
CREATE TABLE warehouses (
    warehouse_id  integer PRIMARY KEY,
    name          text NOT NULL UNIQUE,
    region_id     integer NOT NULL REFERENCES regions,
    capacity      integer NOT NULL
);
CREATE TABLE inventory_levels (
    warehouse_id   integer NOT NULL REFERENCES warehouses,
    product_id     integer NOT NULL REFERENCES products,
    on_hand        integer NOT NULL CHECK (on_hand >= 0),
    reorder_point  integer NOT NULL,
    PRIMARY KEY (warehouse_id, product_id)
);
CREATE TABLE stock_movements (
    movement_id   integer PRIMARY KEY,
    warehouse_id  integer NOT NULL REFERENCES warehouses,
    product_id    integer NOT NULL REFERENCES products,
    moved_at      date NOT NULL,
    quantity      integer NOT NULL,
    reason        text NOT NULL CHECK (reason IN ('receipt', 'sale', 'transfer', 'write_off'))
);

-- Purchasing
CREATE TABLE suppliers (
    supplier_id  integer PRIMARY KEY,
    name         text NOT NULL UNIQUE,
    country      text NOT NULL,
    rating       numeric(2, 1) NOT NULL
);
CREATE TABLE product_suppliers (
    product_id      integer NOT NULL REFERENCES products,
    supplier_id     integer NOT NULL REFERENCES suppliers,
    lead_time_days  integer NOT NULL,
    quoted_cost     numeric(10, 2) NOT NULL,
    PRIMARY KEY (product_id, supplier_id)
);
CREATE TABLE purchase_orders (
    po_id        integer PRIMARY KEY,
    supplier_id  integer NOT NULL REFERENCES suppliers,
    warehouse_id integer NOT NULL REFERENCES warehouses,
    placed_on    date NOT NULL,
    due_on       date NOT NULL,
    received_on  date
);
CREATE TABLE purchase_order_lines (
    po_id       integer NOT NULL REFERENCES purchase_orders,
    line_no     integer NOT NULL,
    product_id  integer NOT NULL REFERENCES products,
    quantity    integer NOT NULL,
    unit_cost   numeric(10, 2) NOT NULL,
    PRIMARY KEY (po_id, line_no)
);

-- Shipping
CREATE TABLE carriers (
    carrier_id  integer PRIMARY KEY,
    name        text NOT NULL UNIQUE,
    mode        text NOT NULL CHECK (mode IN ('ground', 'air', 'sea'))
);
CREATE TABLE shipments (
    shipment_id    integer PRIMARY KEY,
    order_id       integer NOT NULL REFERENCES orders,
    carrier_id     integer NOT NULL REFERENCES carriers,
    warehouse_id   integer NOT NULL REFERENCES warehouses,
    shipped_at     timestamp NOT NULL,
    promised_date  date NOT NULL,
    delivered_at   timestamp,
    freight_cost   numeric(10, 2) NOT NULL
);

-- Payments and returns
CREATE TABLE payments (
    payment_id  integer PRIMARY KEY,
    order_id    integer NOT NULL REFERENCES orders,
    method      text NOT NULL CHECK (method IN ('card', 'paypal', 'bank_transfer', 'gift_card')),
    amount      numeric(12, 2) NOT NULL,
    paid_at     timestamp NOT NULL
);
CREATE TABLE return_requests (
    return_id     integer PRIMARY KEY,
    order_id      integer NOT NULL UNIQUE REFERENCES orders,
    requested_at  timestamp NOT NULL,
    reason        text NOT NULL
);
CREATE TABLE refunds (
    refund_id    integer PRIMARY KEY,
    return_id    integer NOT NULL REFERENCES return_requests,
    amount       numeric(12, 2) NOT NULL,
    refunded_at  timestamp NOT NULL
);
CREATE TABLE gift_cards (
    card_id      integer PRIMARY KEY,
    customer_id  integer NOT NULL REFERENCES customers,
    issued_on    date NOT NULL,
    face_value   numeric(10, 2) NOT NULL,
    balance      numeric(10, 2) NOT NULL
);

-- Marketing
CREATE TABLE campaigns (
    campaign_id  integer PRIMARY KEY,
    name         text NOT NULL UNIQUE,
    channel      text NOT NULL,
    starts_on    date NOT NULL,
    ends_on      date NOT NULL
);
CREATE TABLE campaign_spend (
    campaign_id  integer NOT NULL REFERENCES campaigns,
    spend_date   date NOT NULL,
    cost         numeric(10, 2) NOT NULL,
    impressions  integer NOT NULL,
    clicks       integer NOT NULL,
    PRIMARY KEY (campaign_id, spend_date)
);
CREATE TABLE promo_codes (
    code         text PRIMARY KEY,
    campaign_id  integer NOT NULL REFERENCES campaigns,
    percent_off  integer NOT NULL,
    max_uses     integer NOT NULL,
    times_used   integer NOT NULL
);
CREATE TABLE email_sends (
    send_id      integer PRIMARY KEY,
    campaign_id  integer NOT NULL REFERENCES campaigns,
    customer_id  integer NOT NULL REFERENCES customers,
    sent_at      timestamp NOT NULL,
    opened       boolean NOT NULL,
    clicked      boolean NOT NULL
);

-- HR. Before support, which refers to employees.
CREATE TABLE departments (
    department_id  integer PRIMARY KEY,
    name           text NOT NULL UNIQUE,
    annual_budget  numeric(12, 2) NOT NULL
);
CREATE TABLE employees (
    employee_id    integer PRIMARY KEY,
    full_name      text NOT NULL,
    department_id  integer NOT NULL REFERENCES departments,
    manager_id     integer REFERENCES employees,
    job_title      text NOT NULL,
    hired_on       date NOT NULL,
    left_on        date,
    salary         numeric(10, 2) NOT NULL
);

-- Support and feedback
CREATE TABLE support_tickets (
    ticket_id    integer PRIMARY KEY,
    customer_id  integer NOT NULL REFERENCES customers,
    agent_id     integer NOT NULL REFERENCES employees,
    topic        text NOT NULL,
    priority     text NOT NULL CHECK (priority IN ('low', 'normal', 'urgent')),
    opened_at    timestamp NOT NULL,
    resolved_at  timestamp
);
CREATE TABLE csat_responses (
    ticket_id     integer PRIMARY KEY REFERENCES support_tickets,
    score         integer NOT NULL CHECK (score BETWEEN 1 AND 5),
    responded_at  timestamp NOT NULL
);
CREATE TABLE product_reviews (
    review_id    integer PRIMARY KEY,
    product_id   integer NOT NULL REFERENCES products,
    customer_id  integer NOT NULL REFERENCES customers,
    stars        integer NOT NULL CHECK (stars BETWEEN 1 AND 5),
    reviewed_at  date NOT NULL
);

-- Web analytics
CREATE TABLE web_sessions (
    session_id   integer PRIMARY KEY,
    customer_id  integer REFERENCES customers,
    started_at   timestamp NOT NULL,
    device       text NOT NULL,
    source       text NOT NULL,
    order_id     integer REFERENCES orders
);
CREATE TABLE evt_log (
    evt_id      integer PRIMARY KEY,
    session_id  integer NOT NULL REFERENCES web_sessions,
    evt_ts      timestamp NOT NULL,
    evt_typ     text NOT NULL,
    product_id  integer REFERENCES products
);

-- Finance
CREATE TABLE gl_accts (
    acct_no   integer PRIMARY KEY,
    acct_nm   text NOT NULL UNIQUE,
    acct_typ  text NOT NULL CHECK (acct_typ IN ('REV', 'COGS', 'OPEX'))
);
CREATE TABLE gl_txn (
    txn_id         integer PRIMARY KEY,
    acct_no        integer NOT NULL REFERENCES gl_accts,
    department_id  integer REFERENCES departments,
    post_dt        date NOT NULL,
    amt            numeric(14, 2) NOT NULL
);
CREATE TABLE sales_targets (
    region_id      integer NOT NULL REFERENCES regions,
    quarter_start  date NOT NULL,
    target_amount  numeric(14, 2) NOT NULL,
    PRIMARY KEY (region_id, quarter_start)
);

COMMENT ON TABLE warehouses IS 'Distribution centers that hold and ship stock.';
COMMENT ON TABLE inventory_levels IS 'Current stock of each product in each warehouse.';
COMMENT ON TABLE stock_movements IS 'Sample of stock going in and out of warehouses. Not a complete ledger.';
COMMENT ON TABLE suppliers IS 'Vendors that the shop buys products from.';
COMMENT ON TABLE product_suppliers IS 'Which vendors can deliver which product, with lead time and quoted cost.';
COMMENT ON TABLE purchase_orders IS 'Orders the shop places with suppliers to restock. Not customer orders.';
COMMENT ON TABLE purchase_order_lines IS 'Products and quantities on each purchase order to a supplier.';
COMMENT ON TABLE carriers IS 'Delivery companies.';
COMMENT ON TABLE shipments IS 'Parcels sent to customers, one per order that was not cancelled.';
COMMENT ON TABLE payments IS 'Money received from customers, one row per order that was not cancelled.';
COMMENT ON TABLE return_requests IS 'Customer requests to send an order back, with the reason.';
COMMENT ON TABLE refunds IS 'Money paid back to customers for returned orders.';
COMMENT ON TABLE gift_cards IS 'Prepaid cards with their remaining balance.';
COMMENT ON TABLE campaigns IS 'Marketing campaigns.';
COMMENT ON TABLE campaign_spend IS 'Weekly advertising cost and reach per campaign.';
COMMENT ON TABLE promo_codes IS 'Discount codes handed out in campaigns, with how often each was used.';
COMMENT ON TABLE email_sends IS 'Marketing emails sent to customers, with opens and clicks.';
COMMENT ON TABLE departments IS 'Company departments with their yearly budget.';
COMMENT ON TABLE employees IS 'Staff. full_name and salary are personal data (synthetic here).';
COMMENT ON TABLE support_tickets IS 'Customer service cases.';
COMMENT ON TABLE csat_responses IS 'Customer satisfaction survey answers after a support ticket.';
COMMENT ON TABLE product_reviews IS 'Star ratings that customers gave to products.';
COMMENT ON TABLE web_sessions IS 'Visits to the online store.';
COMMENT ON TABLE evt_log IS 'Clickstream: what visitors did in each web session.';
COMMENT ON TABLE gl_accts IS 'General ledger chart of accounts.';
COMMENT ON TABLE gl_txn IS 'General ledger postings, monthly totals per account.';
COMMENT ON TABLE sales_targets IS 'Quarterly sales goal per region, to compare with net revenue.';
COMMENT ON COLUMN inventory_levels.reorder_point IS 'Restock when on_hand falls below this.';
COMMENT ON COLUMN stock_movements.quantity IS 'Positive for stock coming in, negative for stock going out.';
COMMENT ON COLUMN purchase_orders.received_on IS 'Empty while the delivery is outstanding. Late if after due_on.';
COMMENT ON COLUMN shipments.delivered_at IS 'Empty if still on the way. Late if after promised_date.';
COMMENT ON COLUMN web_sessions.order_id IS 'The order placed in this visit. Empty if the visitor did not buy.';
COMMENT ON COLUMN web_sessions.customer_id IS 'Empty for anonymous visitors.';
COMMENT ON COLUMN evt_log.evt_typ IS 'view, search, add_to_cart or checkout.';
COMMENT ON COLUMN gl_accts.acct_typ IS 'REV is income, COGS is cost of goods sold, OPEX is operating expense.';
COMMENT ON COLUMN gl_txn.amt IS 'Always positive. The account type says whether it is income or cost.';
COMMENT ON COLUMN employees.left_on IS 'Empty for current staff.';

-- Listed one by one, as in 03_readonly_role.sql: a table stays hidden until someone grants it.
-- employees has personal data, so 06_safety.sql grants only some of its columns.
GRANT SELECT ON warehouses, inventory_levels, stock_movements, suppliers, product_suppliers,
    purchase_orders, purchase_order_lines, carriers, shipments, payments, return_requests, refunds,
    gift_cards, campaigns, campaign_spend, promo_codes, email_sends, departments,
    support_tickets, csat_responses, product_reviews, web_sessions, evt_log, gl_accts, gl_txn,
    sales_targets
TO :"reader";

COMMIT;
