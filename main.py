"""B5-2 과제용 커밋 이력 시뮬레이터. 저장소 상태는 실행 중 메모리에 보관한다."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import re
import shlex
from typing import Callable, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class Commit:
    """커밋 하나의 변경 이력 정보를 보관하는 불변 데이터 클래스."""

    commit_id: str
    author: str
    date: datetime
    message: str
    parents: Tuple[str, ...]


def merge_sort(items: List, key: Callable = lambda value: value) -> List:
    """기본 라이브러리 정렬 API 없이 안정적인 병합 정렬을 수행한다."""
    if len(items) < 2:
        return list(items)
    middle = len(items) // 2
    left = merge_sort(items[:middle], key)
    right = merge_sort(items[middle:], key)
    merged = []
    left_index = right_index = 0
    while left_index < len(left) and right_index < len(right):
        if key(left[left_index]) <= key(right[right_index]):
            merged.append(left[left_index])
            left_index += 1
        else:
            merged.append(right[right_index])
            right_index += 1
    merged.extend(left[left_index:])
    merged.extend(right[right_index:])
    return merged


class Repository:
    """커밋 그래프와 브랜치, HEAD, 사용자 및 검색 역색인을 관리한다."""

    def __init__(self) -> None:
        """빈 저장소 상태와 커밋/브랜치/색인 자료구조를 준비한다."""
        self.initialized = False
        self.current_user = ""
        self.head: Optional[str] = None
        self.branches: Dict[str, Optional[str]] = {}
        self.commits: Dict[str, Commit] = {}
        self.children: Dict[str, List[str]] = {}
        self.author_index: Dict[str, List[str]] = {}
        self.keyword_index: Dict[str, List[str]] = {}
        self._next_id = 1

    @staticmethod
    def _tokens(text: str) -> Set[str]:
        """메시지에서 검색 색인에 넣을 단어를 뽑아 소문자화한다."""
        return {word.casefold() for word in re.findall(r"[^\W_]+", text, flags=re.UNICODE)}

    def init(self, user_name: str) -> str:
        """이전 상태를 비우고 사용자, main 브랜치, HEAD를 초기화한다."""
        if not user_name.strip():
            raise ValueError("user name cannot be empty")
        self.__init__()
        self.initialized = True
        self.current_user = user_name.strip()
        self.branches["main"] = None
        self.head = "main"
        return f"Initialized repository for {self.current_user}; switched to main."

    def _require_initialized(self) -> None:
        """초기화 전 명령 실행을 막아 명확한 오류를 낸다."""
        if not self.initialized:
            raise ValueError("run INIT <user_name> first")

    def _current_commit(self) -> Optional[str]:
        """현재 HEAD 브랜치가 가리키는 커밋 ID를 돌려준다."""
        self._require_initialized()
        assert self.head is not None
        return self.branches[self.head]

    def commit(self, message: str) -> Commit:
        """현재 커밋을 부모로 새 커밋을 만들고 브랜치와 색인을 갱신한다."""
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
        # 원본 커밋, 그래프의 역방향 간선, 브랜치 포인터, 검색 색인을 동기화한다.
        self.commits[commit_id] = item
        self.children[commit_id] = []
        if parent:
            self.children.setdefault(parent, []).append(commit_id)
        self.branches[self.head] = commit_id
        self.author_index.setdefault(item.author.casefold(), []).append(commit_id)
        for keyword in self._tokens(item.message):
            self.keyword_index.setdefault(keyword, []).append(commit_id)
        return item

    def create_branch(self, name: str) -> str:
        """현재 커밋을 가리키는 새 브랜치를 만들며 기존 이름은 거부한다."""
        self._require_initialized()
        name = name.strip()
        if not name:
            raise ValueError("branch name cannot be empty")
        if name in self.branches:
            raise ValueError(f"branch already exists: {name}")
        self.branches[name] = self._current_commit()
        return f"Created branch {name}."

    def switch(self, name: str) -> str:
        """HEAD를 지정된 기존 브랜치로 옮긴다."""
        self._require_initialized()
        if name not in self.branches:
            raise ValueError(f"unknown branch: {name}")
        self.head = name
        target = self.branches[name] or "(no commits)"
        return f"Switched to {name} at {target}."

    def _topological_log(self, sort_by: Optional[str]) -> List[Commit]:
        """Kahn 위상 정렬로 부모 우선 로그를 만든다. 준비 집합에서 우선 항목을 직접 고른다."""
        indegree = {commit_id: len(commit.parents) for commit_id, commit in self.commits.items()}

        def priority(commit_id: str):
            item = self.commits[commit_id]
            if sort_by == "author":
                return (item.author.casefold(), item.date, item.commit_id)
            return (item.date, item.commit_id)

        ready = [cid for cid, degree in indegree.items() if degree == 0]
        ordered: List[Commit] = []
        while ready:
            best = 0
            for index in range(1, len(ready)):
                if priority(ready[index]) < priority(ready[best]):
                    best = index
            commit_id = ready.pop(best)
            ordered.append(self.commits[commit_id])
            for child in self.children.get(commit_id, []):
                indegree[child] -= 1
                if indegree[child] == 0:
                    ready.append(child)
        if len(ordered) != len(self.commits):
            raise RuntimeError("commit graph contains a cycle")
        return ordered

    def path(self, start: str, end: str) -> Optional[List[str]]:
        """무방향 부모-자식 그래프에서 BFS 최단 경로를 찾아 ID 목록을 돌려준다."""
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
            # 과제의 PATH 규칙은 무방향이므로 부모와 자식을 모두 이웃으로 본다.
            neighbors = list(self.commits[current].parents)
            for child in self.children.get(current, []):
                if child not in neighbors:
                    neighbors.append(child)
            for neighbor in merge_sort(neighbors):
                if neighbor not in previous:
                    previous[neighbor] = current
                    queue.append(neighbor)
        return None

    def ancestors(self, commit_id: str) -> Optional[List[str]]:
        """스택과 방문 집합으로 대상 커밋의 모든 조상을 중복 없이 찾는다."""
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
        return merge_sort(list(found), key=lambda cid: (self.commits[cid].date, cid))

    def search_keyword(self, keyword: str) -> List[Commit]:
        """키워드 역색인에서 일치하는 커밋을 날짜 순으로 반환한다."""
        ids = self.keyword_index.get(keyword.casefold(), [])
        return merge_sort([self.commits[cid] for cid in ids], key=lambda item: (item.date, item.commit_id))

    def search_author(self, author: str) -> List[Commit]:
        """작성자 역색인에서 일치하는 커밋을 날짜 순으로 반환한다."""
        ids = self.author_index.get(author.casefold(), [])
        return merge_sort([self.commits[cid] for cid in ids], key=lambda item: (item.date, item.commit_id))


def format_commit(item: Commit) -> str:
    """커밋 객체를 LOG/SEARCH에서 읽기 좋은 여러 줄 문자열로 바꾼다."""
    parents = ", ".join(item.parents) if item.parents else "(root)"
    timestamp = item.date.isoformat(timespec="seconds")
    return f"{item.commit_id} | {item.author} | {timestamp} | parents: {parents}\n  {item.message}"


def run_command(repo: Repository, line: str) -> Tuple[bool, str]:
    """명령 한 줄을 해석해 실행하고 (계속 실행 여부, 사용자 출력)을 돌려준다."""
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
        # 아래 분기들이 명령 이름과 인자를 검증하고 Repository 기능을 호출한다.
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
    """대화형 입력 루프를 돌며 명령을 출력하고 EXIT/EOF에 종료한다."""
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

