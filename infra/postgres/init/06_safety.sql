-- Protects personal data with column grants, and creates the audit log.
-- Safe to re-run. To add it to an older database, see "Safety setup" in README.md.

\getenv reader POSTGRES_READER_USER
\getenv personal POSTGRES_PERSONAL_USER
\getenv personal_password POSTGRES_PERSONAL_PASSWORD
\getenv auditor POSTGRES_AUDIT_USER
\getenv auditor_password POSTGRES_AUDIT_PASSWORD

BEGIN;

SELECT format('CREATE ROLE %I', name)
FROM unnest(ARRAY[:'personal', :'auditor']) AS name
WHERE NOT EXISTS (SELECT FROM pg_roles WHERE rolname = name) \gexec

ALTER ROLE :"personal" WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION NOBYPASSRLS
    PASSWORD :'personal_password';
ALTER ROLE :"personal" SET default_transaction_read_only = on;
ALTER ROLE :"personal" SET statement_timeout = '30s';
ALTER ROLE :"auditor" WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION NOBYPASSRLS
    PASSWORD :'auditor_password';

-- Personal data. The columns left out here are listed in infra/catalog/sensitivity.toml.
REVOKE SELECT ON customers, employees FROM :"reader";
GRANT SELECT (customer_id, segment, region_id, created_at) ON customers TO :"reader";
GRANT SELECT (employee_id, department_id, manager_id, job_title, hired_on, left_on)
    ON employees TO :"reader";
-- Used only for a query that the user has approved.
GRANT :"reader" TO :"personal";
GRANT SELECT ON customers, employees TO :"personal";

CREATE SCHEMA IF NOT EXISTS audit;
CREATE TABLE IF NOT EXISTS audit.events (
    event_id       bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    at             timestamptz NOT NULL DEFAULT clock_timestamp(),
    session_id     text NOT NULL,
    event          text NOT NULL,
    tool           text,
    call_id        text,
    inputs         jsonb,
    output         text,
    error_type     text,
    latency_ms     integer,
    row_count      integer,
    input_tokens   integer,
    output_tokens  integer
);
CREATE INDEX IF NOT EXISTS events_session_idx ON audit.events (session_id, event_id);

-- The app can add events and nothing else. The trigger also stops accidents by the owner, who
-- could still remove it on purpose.
GRANT USAGE ON SCHEMA audit TO :"auditor";
GRANT INSERT ON audit.events TO :"auditor";
CREATE OR REPLACE FUNCTION audit.refuse_change() RETURNS trigger LANGUAGE plpgsql AS
$$ BEGIN RAISE EXCEPTION 'the audit log is append-only'; END $$;
CREATE OR REPLACE TRIGGER append_only BEFORE UPDATE OR DELETE OR TRUNCATE ON audit.events
    FOR EACH STATEMENT EXECUTE FUNCTION audit.refuse_change();

COMMIT;
