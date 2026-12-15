"""A small in-memory commit history simulator for the B5-2 assignment."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import heapq
import re
import shlex
from typing import Dict, List, Optional, Set, Tuple


@dataclass(frozen=True)
class Commit:
    commit_id: str
    author: str
    date: datetime
    message: str
    parents: Tuple[str, ...]


class Repository:
    """Stores commits, branch pointers, HEAD, and derived search indexes."""

    def __init__(self) -> None:
        self.initialized = False
        self.current_user = ""
        self.head: Optional[str] = None
        self.branches: Dict[str, Optional[str]] = {}
        self.commits: Dict[str, Commit] = {}
        self.children: Dict[str, Set[str]] = {}
        self.author_index: Dict[str, Set[str]] = {}
        self.keyword_index: Dict[str, Set[str]] = {}
        self._next_id = 1

    @staticmethod
    def _tokens(text: str) -> Set[str]:
        return {word.casefold() for word in re.findall(r"[^\W_]+", text, flags=re.UNICODE)}

    def init(self, user_name: str) -> str:
        if not user_name.strip():
            raise ValueError("user name cannot be empty")
        self.__init__()
        self.initialized = True
        self.current_user = user_name.strip()
        self.branches["main"] = None
        self.head = "main"
        return f"Initialized repository for {self.current_user}; switched to main."

    def _require_initialized(self) -> None:
        if not self.initialized:
            raise ValueError("run INIT <user_name> first")

    def _current_commit(self) -> Optional[str]:
        self._require_initialized()
        assert self.head is not None
        return self.branches[self.head]

    def commit(self, message: str) -> Commit:
        parent = self._current_commit()
        commit_id = f"C{self._next_id:06d}"
        self._next_id += 1
        item = Commit(
            commit_id=commit_id,
            author=self.current_user,
            date=datetime.now(timezone.utc),
            message=message.strip(),
            parents=(parent,) if parent else (),
        )
        self.commits[commit_id] = item
        self.children[commit_id] = set()
        if parent:
            self.children.setdefault(parent, set()).add(commit_id)
        self.branches[self.head] = commit_id
        self.author_index.setdefault(item.author.casefold(), set()).add(commit_id)
        for keyword in self._tokens(item.message):
            self.keyword_index.setdefault(keyword, set()).add(commit_id)
        return item

    def create_branch(self, name: str) -> str:
        self._require_initialized()
        name = name.strip()
        if not name:
            raise ValueError("branch name cannot be empty")
        if name in self.branches:
            raise ValueError(f"branch already exists: {name}")
        self.branches[name] = self._current_commit()
        return f"Created branch {name}."

    def switch(self, name: str) -> str:
        self._require_initialized()
        if name not in self.branches:
            raise ValueError(f"unknown branch: {name}")
        self.head = name
        target = self.branches[name] or "(no commits)"
        return f"Switched to {name} at {target}."

    def _topological_log(self, sort_by: Optional[str]) -> List[Commit]:
        # An edge parent -> child makes Kahn's order satisfy parent-before-child.
        indegree = {commit_id: len(commit.parents) for commit_id, commit in self.commits.items()}

        def priority(commit_id: str):
            item = self.commits[commit_id]
            if sort_by == "date":
                return (item.date, item.commit_id)
            if sort_by == "author":
                return (item.author.casefold(), item.date, item.commit_id)
            return (item.date, item.commit_id)

        ready = [(priority(cid), cid) for cid, degree in indegree.items() if degree == 0]
        heapq.heapify(ready)
        ordered: List[Commit] = []
        while ready:
            _, commit_id = heapq.heappop(ready)
            ordered.append(self.commits[commit_id])
            for child in self.children.get(commit_id, set()):
                indegree[child] -= 1
                if indegree[child] == 0:
                    heapq.heappush(ready, (priority(child), child))
        if len(ordered) != len(self.commits):
            raise RuntimeError("commit graph contains a cycle")
        return ordered

    def path(self, start: str, end: str) -> Optional[List[str]]:
        if start not in self.commits or end not in self.commits:
            return None
        queue = [start]
        previous: Dict[str, Optional[str]] = {start: None}
        cursor = 0
        while cursor < len(queue):
            current = queue[cursor]
            cursor += 1
            if current == end:
                route: List[str] = []
                node: Optional[str] = end
                while node is not None:
                    route.append(node)
                    node = previous[node]
                return list(reversed(route))
            neighbors = set(self.commits[current].parents) | self.children.get(current, set())
            for neighbor in sorted(neighbors):
                if neighbor not in previous:
                    previous[neighbor] = current
                    queue.append(neighbor)
        return None

    def ancestors(self, commit_id: str) -> Optional[List[str]]:
        if commit_id not in self.commits:
            return None
        found: Set[str] = set()
        stack = list(self.commits[commit_id].parents)
        while stack:
            current = stack.pop()
            if current in found:
                continue
            found.add(current)
            stack.extend(self.commits[current].parents)
        return sorted(found, key=lambda cid: (self.commits[cid].date, cid))

    def search_keyword(self, keyword: str) -> List[Commit]:
        ids = self.keyword_index.get(keyword.casefold(), set())
        return sorted((self.commits[cid] for cid in ids), key=lambda item: (item.date, item.commit_id))

    def search_author(self, author: str) -> List[Commit]:
        ids = self.author_index.get(author.casefold(), set())
        return sorted((self.commits[cid] for cid in ids), key=lambda item: (item.date, item.commit_id))


def format_commit(item: Commit) -> str:
    parents = ", ".join(item.parents) if item.parents else "(root)"
    timestamp = item.date.isoformat(timespec="seconds")
    return f"{item.commit_id} | {item.author} | {timestamp} | parents: {parents}\n  {item.message}"


def run_command(repo: Repository, line: str) -> Tuple[bool, str]:
    try:
        parts = shlex.split(line)
    except ValueError as error:
        return True, f"Parse error: {error}"
    if not parts:
        return True, ""
    command = parts[0].upper()
    args = parts[1:]
    try:
        if command == "EXIT":
            return False, "Bye."
        if command == "HELP":
            return True, (
                "Commands: INIT <user_name>, COMMIT <message>, BRANCH <name>, SWITCH <name>, "
                "LOG [--sort-by=date|author], PATH <a> <b>, ANCESTORS <hash>, "
                "SEARCH <keyword>, SEARCH --author=<name>, STATUS, HELP, EXIT"
            )
        if command == "INIT":
            if len(args) != 1:
                raise ValueError("usage: INIT <user_name>")
            return True, repo.init(args[0])
        if command == "COMMIT":
            if not args:
                raise ValueError('usage: COMMIT "message"')
            item = repo.commit(" ".join(args))
            return True, f"Created {item.commit_id} on {repo.head}."
        if command == "BRANCH":
            if len(args) != 1:
                raise ValueError("usage: BRANCH <name>")
            return True, repo.create_branch(args[0])
        if command == "SWITCH":
            if len(args) != 1:
                raise ValueError("usage: SWITCH <name>")
            return True, repo.switch(args[0])
        if command == "LOG":
            sort_by = None
            if args:
                if len(args) != 1 or not args[0].startswith("--sort-by="):
                    raise ValueError("usage: LOG [--sort-by=date|author]")
                sort_by = args[0].split("=", 1)[1]
                if sort_by not in {"date", "author"}:
                    raise ValueError("sort key must be date or author")
            items = repo._topological_log(sort_by)
            return True, "\n".join(map(format_commit, items)) if items else "No commits."
        if command == "PATH":
            if len(args) != 2:
                raise ValueError("usage: PATH <hash-a> <hash-b>")
            route = repo.path(args[0], args[1])
            return True, "No path" if route is None else " -> ".join(route)
        if command == "ANCESTORS":
            if len(args) != 1:
                raise ValueError("usage: ANCESTORS <hash>")
            result = repo.ancestors(args[0])
            return True, "Unknown commit" if result is None else (", ".join(result) or "No ancestors.")
        if command == "SEARCH":
            if len(args) == 1 and args[0].startswith("--author="):
                author = args[0].split("=", 1)[1]
                if not author:
                    raise ValueError("author cannot be empty")
                matches = repo.search_author(author)
            elif len(args) == 1:
                matches = repo.search_keyword(args[0])
            else:
                raise ValueError("usage: SEARCH <keyword> | SEARCH --author=<name>")
            return True, "\n".join(map(format_commit, matches)) if matches else "No matches."
        if command == "STATUS":
            repo._require_initialized()
            current = repo.branches[repo.head] or "(no commits)"
            return True, f"User: {repo.current_user}\nBranch: {repo.head}\nHEAD: {current}"
        return True, f"Unknown command: {command}. Type HELP."
    except (ValueError, RuntimeError) as error:
        return True, f"Error: {error}"


def main() -> None:
    repo = Repository()
    print("B5-2 commit history simulator. Type HELP for commands; EXIT to quit.")
    while True:
        try:
            line = input("> ")
        except EOFError:
            print()
            break
        keep_running, output = run_command(repo, line)
        if output:
            print(output)
        if not keep_running:
            break


if __name__ == "__main__":
    main()

