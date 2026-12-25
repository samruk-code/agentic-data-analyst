"""Updates the schema search index: uv run python -m app.index_schema

Only new and changed tables are embedded, so it is cheap to run every night. The chat also does
this when it starts.
"""

import sys

from sqlalchemy.exc import OperationalError

from app.config import get_settings
from app.db import create_readonly_engine
from tools.schema_index import open_schema_index
from tools.schema_models import ModelUnavailable


def main() -> int:
    settings = get_settings()
    engine = create_readonly_engine(settings)
    try:
        with open_schema_index(settings) as index:
            print(f"Tables: {index.refresh(engine)}.")
    except OperationalError:
        print("Postgres is not reachable.", file=sys.stderr)
        return 1
    except ModelUnavailable as error:
        print(f"The model {error} could not be downloaded or loaded.", file=sys.stderr)
        return 1
    finally:
        engine.dispose()
    return 0


if __name__ == "__main__":
    sys.exit(main())
