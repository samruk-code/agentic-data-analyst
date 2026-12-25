"""Manages who may use the web app: uv run python -m app.users --help"""

import argparse
import getpass
import shutil
import sys

from sqlalchemy.exc import OperationalError

from agent.checkpoints import open_sessions
from app.accounts import AccountError, Accounts
from app.config import get_settings
from tools.registry import DATABASE, FILES


def _password() -> str:
    if not sys.stdin.isatty():
        return sys.stdin.readline().rstrip("\n")
    password = getpass.getpass("Password: ")
    if getpass.getpass("Again: ") != password:
        raise AccountError("The passwords differ.")
    return password


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="app.users", description="Users of the web app.")
    commands = parser.add_subparsers(dest="command", required=True)
    add = commands.add_parser("add", help="add a user. Asks for the password")
    add.add_argument("username")
    add.add_argument("--no-database", action="store_true", help="only their own files")
    add.add_argument("--no-files", action="store_true", help="only the database")
    add.add_argument(
        "--personal-data",
        action="store_true",
        help="may approve queries on personal data, such as customer names",
    )
    remove = commands.add_parser("remove", help="delete a user with their files and conversations")
    remove.add_argument("username")
    commands.add_parser("list", help="show all users")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    settings = get_settings()
    try:
        accounts = Accounts(settings)
    except OperationalError:
        print("Postgres is not reachable. Start it: docker compose up -d --wait", file=sys.stderr)
        return 2
    try:
        if args.command == "add":
            sources = {DATABASE} - ({DATABASE} if args.no_database else set())
            sources |= set() if args.no_files else {FILES}
            user = accounts.add_user(args.username, _password(), sources, args.personal_data)
            print(f"Added {user.username}.")
        elif args.command == "remove":
            found = [user for user in accounts.users() if user.username == args.username.lower()]
            with open_sessions(settings) as sessions:
                for item in accounts.conversations(found[0]) if found else ():
                    sessions.saver.delete_thread(item["session_id"])
            user = accounts.remove_user(args.username)
            if user is None:
                raise AccountError(f"There is no user {args.username!r}.")
            for folder in (settings.upload_dir, settings.artifact_dir):
                shutil.rmtree(folder / "users" / user.user_id, ignore_errors=True)
            print(f"Removed {user.username}.")
        else:
            for user in accounts.users():
                rights = [*sorted(user.sources), *(["personal data"] * user.approve_personal)]
                print(f"{user.username:<24} {', '.join(rights) or 'nothing'}")
    except AccountError as error:
        print(error, file=sys.stderr)
        return 1
    finally:
        accounts.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
