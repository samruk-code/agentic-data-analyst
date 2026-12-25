-- The role the agent's tools connect with. It can read the shop tables and nothing else.
-- Safe to re-run on an existing database:
--   docker compose up -d --wait
--   docker compose exec postgres sh -c 'psql -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB" -f /docker-entrypoint-initdb.d/03_readonly_role.sql'

\getenv reader POSTGRES_READER_USER
\getenv reader_password POSTGRES_READER_PASSWORD

-- Refuse to downgrade the owner if both settings name the same role.
SELECT :'reader' = current_user AS same_role \gset
\if :same_role
    \warn 'POSTGRES_READER_USER must differ from POSTGRES_USER'
    SELECT 1 / 0;
\endif

SELECT format('CREATE ROLE %I', :'reader')
WHERE NOT EXISTS (SELECT FROM pg_roles WHERE rolname = :'reader') \gexec

ALTER ROLE :"reader" WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION NOBYPASSRLS
    PASSWORD :'reader_password';
ALTER ROLE :"reader" SET default_transaction_read_only = on;
ALTER ROLE :"reader" SET statement_timeout = '30s';

-- PUBLIC may create temporary tables by default, and every role inherits that.
SELECT format('REVOKE TEMPORARY ON DATABASE %I FROM PUBLIC', current_database()) \gexec
REVOKE CREATE ON SCHEMA public FROM PUBLIC;

GRANT USAGE ON SCHEMA public TO :"reader";
-- Listed one by one, so a table added later stays hidden until someone grants it.
-- customers has personal data, so 06_safety.sql grants only some of its columns.
GRANT SELECT ON regions, products, orders, order_items TO :"reader";
