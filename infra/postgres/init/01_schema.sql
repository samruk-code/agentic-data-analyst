-- Demo shop schema: regions, customers, products, orders, order_items.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE regions (
    region_id  integer PRIMARY KEY,
    name       text NOT NULL UNIQUE
);

CREATE TABLE customers (
    customer_id  integer PRIMARY KEY,
    name         text NOT NULL,
    email        text NOT NULL UNIQUE,
    segment      text NOT NULL CHECK (segment IN ('consumer', 'small_business', 'enterprise')),
    region_id    integer NOT NULL REFERENCES regions,
    created_at   date NOT NULL
);

CREATE TABLE products (
    product_id  integer PRIMARY KEY,
    name        text NOT NULL UNIQUE,
    category    text NOT NULL,
    unit_price  numeric(10, 2) NOT NULL CHECK (unit_price > 0),
    unit_cost   numeric(10, 2) NOT NULL CHECK (unit_cost > 0)
);

CREATE TABLE orders (
    order_id      integer PRIMARY KEY,
    customer_id   integer NOT NULL REFERENCES customers,
    ordered_at    timestamp NOT NULL,
    status        text NOT NULL CHECK (status IN ('completed', 'cancelled', 'returned'))
);

CREATE TABLE order_items (
    order_id    integer NOT NULL REFERENCES orders,
    line_no     integer NOT NULL,
    product_id  integer NOT NULL REFERENCES products,
    quantity    integer NOT NULL CHECK (quantity > 0),
    unit_price  numeric(10, 2) NOT NULL CHECK (unit_price > 0),
    discount    numeric(3, 2) NOT NULL CHECK (discount >= 0 AND discount < 1),
    PRIMARY KEY (order_id, line_no)
);

CREATE INDEX ON customers (region_id);
CREATE INDEX ON orders (customer_id);
CREATE INDEX ON orders (ordered_at);
CREATE INDEX ON order_items (product_id);

COMMENT ON TABLE regions IS 'Sales regions.';
COMMENT ON TABLE customers IS 'Customers. name and email are personal data (synthetic here).';
COMMENT ON TABLE products IS 'Product catalog with current list price and cost.';
COMMENT ON TABLE orders IS 'One row per order.';
COMMENT ON TABLE order_items IS 'Order lines. Net revenue = quantity * unit_price * (1 - discount).';
COMMENT ON COLUMN customers.created_at IS 'Signup date. Never later than the first order.';
COMMENT ON COLUMN orders.status IS 'completed, cancelled or returned. Revenue normally counts completed only.';
COMMENT ON COLUMN order_items.unit_price IS 'Price charged at the time of the order, before discount.';
COMMENT ON COLUMN order_items.discount IS 'Fraction off the unit price, e.g. 0.10 is 10%.';
