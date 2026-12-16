# The memex format

The shared convention for everyone who writes to a memex repository: memex-mcp, and clients that keep their own clone (a
sync script on a laptop, an editor such as Obsidian, an assistant working in the clone). memex-mcp enforces it for the
writes that go through it, and enforces more than a client has to follow; the [last section](#who-follows-what) says
which rule binds whom. How the server itself writes, pushes and reports is described under
[Writing](../README.md#architecture) in the README.

## Layout

The repository has one top-level folder per area: a private area per person (`alice/`, `bob/`) and a shared one
(`household/`). memex-mcp reads only the areas it is configured for and ignores every other top-level folder.

```text
alice/
  profile.md                optional personal facts
  wiki/
    _master-index.md
    networking/
      _index.md
      dns.md
  archive/                  historical notes
  workspace/                work files for clients with a clone
household/
  wiki/
    home/
      _index.md
      wifi.md
```

People can write their own profile and wiki pages in their areas. The shared area has no profile. Archive entries are
searchable history. The server skips `<area>/workspace/` in search, listings and reads. Anyone with the git clone still
has these files. Existing `memory/` files remain readable during migration. The server never moves them. Switch all
writers before moving data and rebuild the search index on upgrade.

## Indexes

Each new wiki page belongs to a topic, the first folder under `wiki/`. Deeper folders belong to that topic. Profiles and
notes under a `daily/` folder take no index entry.

Migrated indexes may group imported pages under `## Import` using full paths and aliases such as
`[[wiki/networking/dns|dns]]`. This keeps ambiguous names distinct. Imported links need no generated descriptions.

On creation append `- [[dns]] — Local resolver` to the requested `##` section of the topic's `_index.md`, using the
filename without `.md`. Match existing section names ignoring case. Create a missing section at the end and start a
missing index with the topic name as its heading.

For a new topic append `- [[wiki/networking/_index|networking]] — Home network` to the first section of
`wiki/_master-index.md` or the end of the file if it has no sections. Skip an existing identical link. A missing master
index starts with `# Wiki master index` and `## Topics`. Each description fits on one line of at most 300 characters.
Commit all index changes with the page. Clean up deleted pages' links manually.

## Frontmatter

A note may begin with a YAML block, for example:

```markdown
---
type: project
name: dns
description: The resolver, its upstreams and the local zone
---
```

memex-mcp neither reads nor checks it. Dates are not part of the frontmatter: memex-mcp takes them from git and returns
them with every search hit and `read`, as the README defines them under [Clone and index](../README.md#architecture).

Planned, not yet in use: `supersedes:` and `superseded-by:`, which will link a note to a revised version written as a
new note.

## Protected files

- `CLAUDE.md`, `CLAUDE.local.md` and `AGENTS.md`, in any folder, are read by assistants (Claude Code and others) that
  open the folder. memex-mcp never creates, changes or deletes them, nor a folder of such a name, in any letter case and
  also with trailing dots or spaces.
- Index files (`MEMORY.md`, `_index.md`, `_master-index.md`) change only through creating a note, which adds the note's
  line and, when needed, creates the index, a section or the topic's line in the master index; and through cleanup.
  memex-mcp treats these names like the protected ones: in any letter case, and as folder names too.

## Commits

One commit per change. The message is English, with no type or scope:

- one file: `<writer>: <action> <path>`, for example `memex-mcp: append alice/wiki/daily/2026-10-10.md`;
- several files: `<writer>: <N> files in <folder>`, naming the deepest folder they share (or `<writer>: <N> files` when
  they share none), then a blank line and one `<action> <path>` per file:

  ```text
  memex-mcp: 3 files in alice/wiki

  create alice/wiki/cooking/bread.md
  create alice/wiki/cooking/_index.md
  update alice/wiki/_master-index.md
  ```

The writer is the program that commits: `memex-mcp` for the server, the machine's name for a clone (`laptop`). The
actions are `create`, `update`, `append` and `delete`. The commit's author is who stands behind the change; memex-mcp
commits as itself. A message never carries a note's content. Since version 0.4.0, memex-mcp ends each message with a git
trailer naming the OAuth client the write came through, for example `Memex-Client: memex-openwebui`, so that the writes
from one front end, such as a chat, can be found and reverted: `git log --format='%(trailers:key=Memex-Client)'` lists
the client of every commit that carries one.

## Sync and conflicts

Writers push to the followed branch (`main`); nobody force-pushes it. Before pushing, a writer fetches and rebases its
own commits onto the remote.

When that rebase conflicts, the writer pushes its own state to a branch `conflict/<writer>-<date>`, for example
`conflict/memex-mcp-2026-10-10` (`-2`, `-3` for further conflicts on the same day), goes on from the remote's state, and
tells a person. Resolving the conflict and then deleting the branch is up to a person; memex-mcp reports
`"repo":"conflict"` on `/healthz` while one of its own conflict branches exists.

## Who follows what

A client with a clone must follow three rules: the commit message format, the conflict branches, and a new note's index
line in the commit that creates the note. Every other rule holds only for writes through memex-mcp.

| Rule                                                                                   | memex-mcp, for writes through it | A client with a clone |
| -------------------------------------------------------------------------------------- | -------------------------------- | --------------------- |
| Commit messages, conflict branches                                                     | done                             | must follow           |
| A new note's index line, in the same commit                                            | enforced                         | must follow           |
| Write only in your own areas                                                           | enforced                         | —                     |
| Write only `.md` notes under `<area>/wiki/` or your own `<area>/profile.md`            | enforced                         | —                     |
| No hidden files, no symlinks                                                           | enforced                         | —                     |
| Protected files and index files                                                        | enforced                         | —                     |
| New wiki notes only in a topic folder                                                  | enforced                         | —                     |
| A note at most 64 KiB after a write (`write.max_note_bytes`)                           | enforced                         | —                     |
| No machine secrets (private keys, access tokens) in written text or paths              | enforced                         | —                     |
| Index texts and paths without control or format characters, `<!--` or a word-start `@` | enforced                         | —                     |

git has no rights per folder: whoever has a clone can read every area, and whoever may push can write every area. The
rights hold only for access through memex-mcp.
