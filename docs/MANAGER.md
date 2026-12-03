<!-- Written by scripts/manager_guide.py from the running UI: change the scenes there, then run it. -->

# LynxManager

LynxManager is the local web page that sets Lynx up without a terminal: add a project, try a search, connect your AI editor. Start it with `lynx manager ui` (or the desktop installer); it listens on `127.0.0.1` only.

The pictures below were taken from the current version, on a clone of Lynx's own repository as the sample project.

## Simple mode

### First launch

On a new install the dashboard lists the three steps to a working setup. The sidebar switches between Simple and Expert mode: Simple shows what everyone needs, Expert adds diagnostics and the raw config.

<img src="img/manager/01-first-launch.png" alt="First launch" width="900">

1. the three steps, ticked off as you go
2. add a project folder
3. Simple or Expert mode

### Add a project

Pick the folder of your repository with Browse, or paste its path, then Detect: Lynx scans the folder and fills in the file types it found. The graph and the file watcher are on by default. Add starts the first index build right away.

<img src="img/manager/02-add-project.png" alt="Add a project" width="900">

1. the project folder
2. Detect fills in the file types
3. the name your AI editor sees
4. add it and build the index

### The project is ready

Once the index is built the project shows as Ready. The cards at the top count indexed projects and connected editors, and show the result of the health check.

<img src="img/manager/03-dashboard.png" alt="The project is ready" width="900">

1. how many projects are indexed
2. editors that already use Lynx
3. the project, indexed and searchable

### Try a search

The Playground runs the same search your AI editor gets over MCP. Ask in plain words, or paste a symbol name: each result is a whole function or class, with its file, lines and score.

<img src="img/manager/04-search.png" alt="Try a search" width="900">

1. the project to search
2. a question in plain words, or a name
3. results with file, lines and code

### Connect your AI editor

Connect AI writes the Lynx entry into your editor's MCP config with one click, keeps a backup, and leaves your other servers alone. Editors that are not installed are listed at the bottom; any MCP client can use the snippet in the last card.

<img src="img/manager/05-connect.png" alt="Connect your AI editor" width="900">

1. one click per editor
2. the same entry, for any other MCP client

## Expert mode

### Expert mode

Expert mode adds the details: chunks and graph size per project, which process keeps each index current, and the Config, Doctor and OpenAPI pages.

<img src="img/manager/06-expert-dashboard.png" alt="Expert mode" width="900">

1. the switch
2. who keeps this index current
3. Config, Doctor, OpenAPI

### A project's page

Every project has a page with its index and graph status, a rebuild button and the way to remove it, with or without its index.

<img src="img/manager/07-project.png" alt="A project's page" width="900">

1. index status
2. the code graph
3. rebuild
4. remove it

### Code-aware tools

The Code-aware tab runs the tools that read the code graph: here `describe_symbol`, a function's code, callers and callees in one answer. The output is the text your AI editor receives.

<img src="img/manager/08-code-aware.png" alt="Code-aware tools" width="900">

1. Code-aware tools
2. the answer the AI gets

### The code graph

The Graph tab asks the graph directly: callers, callees, subclasses, imports, paths between two symbols. Here, who calls `fuse`.

<img src="img/manager/09-graph.png" alt="The code graph" width="900">

1. the question
2. resolved edges, with file and line

### The architecture map

The Architecture page draws the code graph folder by folder: here the folder that builds the graph, with the code that uses it on the left and what it uses on the right. Each part stands to the left of what it uses, and a red line marks a link that closes a cycle. Colour by reads git or the tests: here the hotspots, files both complex and often changed.

<img src="img/manager/10-architecture.png" alt="The architecture map" width="900">

1. which links to draw
2. colour by git or by the tests
3. what the colours mean

### A part of the map

A click on a part lists what it depends on and what uses it, with how many references each way, and its largest files or the types it defines. Its links shows the part alone with its neighbours; a click on a line lists the code behind it.

<img src="img/manager/11-architecture-part.png" alt="A part of the map" width="900">

1. the part, its links and its files

### What git knows about a file

The Git tab asks git what an agent should know before it edits a file: how often it changes, who wrote it, the files that usually change in the same commits, and its fix commits.

<img src="img/manager/12-history.png" alt="What git knows about a file" width="900">

1. a file or a folder
2. churn, owners, partners, fixes

### What a change may break

After an edit, `change_risk` reads the uncommitted changes (or a branch against its base): the symbols they touch, the code outside the change that uses them, the files that usually change with them and were left out, the tests that reach them, and the size of the change against recent commits.

<img src="img/manager/13-change-risk.png" alt="What a change may break" width="900">

1. empty: the uncommitted changes
2. what the change touches and may break

### Hotspots

`health` ranks the files that are both complex and often changed, and checks the ranking on the repository itself: scored with the history up to 90 days ago, how many of its top files had a fix commit since.

<img src="img/manager/14-health.png" alt="Hotspots" width="900">

1. a folder, or the whole source
2. the hotspots and the check

### What to fix first

The view "fix first" lists what the syntax tree shows in a folder (long, deeply nested or repeated code, empty catch blocks, work inside loops), the serious ones in code that changes first, each with its first step and the tests that reach it. The mark field keeps a verdict on a finding by its id.

<img src="img/manager/15-health-queue.png" alt="What to fix first" width="900">

1. the view
2. a verdict on a finding
3. the findings, in order

### The wiki

The Wiki page gives each folder and file a page built from the code, with no model: what it is for, its public symbols and their signatures, what it uses and what uses it, the tests that reach it, and from git its owners and latest commits. Every path links to its own page.

<img src="img/manager/16-wiki.png" alt="The wiki" width="900">

1. the file and what it is for
2. its public symbols
3. what uses it, by references
4. its latest commits

### Doctor

Doctor runs the same checks as `lynx manager doctor`: the config, the embedding model, each index and the editors connected.

<img src="img/manager/17-doctor.png" alt="Doctor" width="900">

### Config

The raw `config.json`, with the validation the command line uses and a backup of the previous version on every save.

<img src="img/manager/18-config.png" alt="Config" width="900">
