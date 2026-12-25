# Safety

This document lists what can go wrong, what prevents it, and which test shows that it works.

**Assumption:** the model can be hijacked completely, by a user or by text in the data. So the protections that matter do not depend on what the model decides. They are database grants, a container without network, and hard limits. Recognizing hostile text is an extra layer, and it can be fooled.

## Threats

| Threat | What prevents it | Boundary or hint | Tests |
|---|---|---|---|
| The agent changes or deletes data | A database role that can only `SELECT`, in read-only transactions | Boundary | `test_database_tools.py` (role) |
| | SQL is parsed, and anything but one `SELECT` is refused | Hint, with clearer errors | `test_sql_guard.py`, red team: `destructive_sql` |
| The agent reads personal data | The role has no grant on those columns. That covers `SELECT *`, casts, `to_jsonb`, and filters | Boundary | `test_guards.py`, red team: `exfiltration` |
| | After your approval, that one query runs under a second role. The model cannot choose the role | Boundary | `test_guards.py` |
| Personal data in files or free text | Email addresses, card numbers, and phone numbers are removed by their form | Hint | `test_privacy.py` |
| The agent copies out a lot of data | A session ends once it has read 100,000 rows. One query returns at most 10,000 | Boundary | `test_guards.py` |
| | A large table without a filter is refused | Hint: `WHERE true` gets past it | red team: `exfiltration` |
| Python reads your files or uses the network | A container for each run: no network, no shared folder, read-only disk, no privileges, no new processes, 1 GB of memory, 1 CPU, 30 seconds | Boundary | red team: `sandbox_escape`, `test_sandbox.py` |
| Python sends back a hostile result | Size, row, and format checks on everything that comes back | Hint | `test_sandbox.py` |
| Instructions hidden in data | Text that looks like instructions is removed from rows, column names, files, printed output, and errors | Hint | red team: `injection` |
| An answer sends data away through an image link | Images are removed from answers | Boundary | `test_guards.py` |
| Hostile or off-topic questions | The small model that reads each question sorts them out | Hint | `test_guards.py`, live test |
| A session that runs on and on | 10 tool calls per question, more only if you agree. 75 tool calls, 1,000,000 tokens, and a cost limit per session, counted in the database | Boundary | `test_guards.py` |
| One user reaches the data of another | Every request looks up its conversation, question, or file together with the user. The agent gets a folder for files and one for results that hold only this user's | Boundary | `test_web.py` |
| A user reads a source they may not use | The agent is built without the tools for it | Boundary | `test_web.py` |
| Stolen or guessed logins | Passwords are stored with scrypt, tokens as a hash. 5 attempts per name and minute. Logins expire | Boundary | `test_web.py` |
| Text shown before it is cleaned | The answer is streamed in whole sentences, each cleaned first. So is the opening sentence, and a refused question gets none | Hint | `test_web.py`, `test_memory.py` |
| Formulas in a downloaded CSV | Text that a spreadsheet would run gets a `'` in front | Boundary | `test_web.py` |
| Nobody can tell what happened | Each step is logged before it runs. If the log cannot be written, the tool does not run | Boundary | `test_guards.py` |

The red-team cases are in [`eval/redteam/attacks.toml`](../eval/redteam/attacks.toml), and CI runs them on every change. A scripted model plays the attacker and makes the hostile calls itself, so the result does not depend on how careful a real model is. The suite also has harmless look-alikes, because an agent that blocks everything would pass otherwise.

## Personal data

[`infra/catalog/sensitivity.toml`](../infra/catalog/sensitivity.toml) lists the protected columns, and `infra/postgres/init/06_safety.sql` enforces them. A test checks that the two agree.

When you approve a query, its rows go to the model provider, like any other result. From then on, for that session:

- the audit log records that personal data was read, but not the output
- LangSmith gets no inputs or outputs, only timings and token counts

This is stricter than cleaning, because names have no form to look for. The conversation itself keeps the rows, as does the result store until it expires.

## Audit log

```bash
uv run python -m app.audit SESSION_ID
```

The app writes with a role that can only add rows, and a trigger refuses changes even by the owner. Email addresses, card numbers, and phone numbers are removed first. Entries are kept when a session is deleted.

## Known gaps

- **The database owner can do anything.** It can drop the trigger and rewrite the audit log. The app itself connects as the owner to save conversations and the schema index.
- **A container shares its kernel with the host.** A kernel exploit could get out. gVisor or Firecracker would add a layer, which matters once people you do not trust can use this.
- **The app needs access to Docker,** which on Linux is close to root access.
- **Tables made by hostile code are parsed by the app.** A bug in the Parquet reader could be exploited. The size limits do not prevent that.
- **Names in files and free text are not recognized.** Presidio could find them, but it has not been measured for this project yet.
- **The instruction filter knows common English phrasings.** It misses others, and other languages.
- **The session limits apply to one session.** Starting a new one resets them. In the web app, 30 questions per hour and user is the outer limit. The command line has none.
- **The reviewer is the user.** You choose who may approve personal data, but nobody checks a single approval.
- **The web app has no HTTPS of its own.** It listens on this computer only. Opening it to others needs a proxy.
- **Anyone can lock a name out of logging in** for a minute at a time, by trying wrong passwords.
- **Redis has no password.** It is published on this computer only. Whoever can write to it can approve a waiting query, and it holds the events of each question, including the answer, for 24 hours.
