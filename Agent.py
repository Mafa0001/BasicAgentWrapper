#!/usr/bin/env python3
import os
import sys
import json
import re
import fnmatch
import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict, field
import requests


# ==================== CONFIGURATION & STATE ====================

@dataclass
class AppState:
    hf_token: str = ""
    model: str = "Qwen/Qwen2.5-Coder-32B-Instruct"
    current_workspace: str = ""
    prompt_history: List[Dict[str, Any]] = field(default_factory=list)


class InvisibleVC:
    @staticmethod
    def capture_snapshot(workspace: Path) -> List[Dict[str, str]]:
        snapshot = []
        ignore_patterns = [".agent_internal*", "*.json", "__pycache__*", ".*"]
        for p in workspace.rglob("*"):
            if p.is_file():
                rel_str = str(p.relative_to(workspace))
                if any(fnmatch.fnmatch(rel_str, pat) or fnmatch.fnmatch(p.name, pat) for pat in ignore_patterns):
                    continue
                try:
                    snapshot.append({
                        "rel_path": rel_str,
                        "content": p.read_text(encoding='utf-8', errors='ignore')
                    })
                except Exception:
                    pass
        return snapshot

    @staticmethod
    def restore_snapshot(workspace: Path, snapshot_files: List[Dict[str, str]]):
        ignore_patterns = [".agent_internal*", "*.json", "__pycache__*", ".*"]
        for p in list(workspace.rglob("*")):
            if p.is_file():
                rel_str = str(p.relative_to(workspace))
                if not any(fnmatch.fnmatch(rel_str, pat) or fnmatch.fnmatch(p.name, pat) for pat in ignore_patterns):
                    try:
                        p.unlink()
                    except Exception:
                        pass

        for file_data in snapshot_files:
            target_path = workspace / file_data["rel_path"]
            target_path.parent.mkdir(parents=True, exist_ok=True)
            target_path.write_text(file_data["content"], encoding='utf-8')


# ==================== ENGINE & TOOLS ====================

class AgentWorkspace:
    def __init__(self, root_path: str):
        self.root = Path(root_path).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.ignore_patterns = [".agent_internal*", "*.json", "__pycache__*", ".*"]

    def _should_ignore(self, path: Path) -> bool:
        rel_str = str(path.relative_to(self.root))
        return any(fnmatch.fnmatch(rel_str, pat) or fnmatch.fnmatch(path.name, pat) for pat in self.ignore_patterns)

    def list_all_files(self) -> List[str]:
        files = []
        for p in self.root.rglob("*"):
            if p.is_file() and not self._should_ignore(p):
                files.append(str(p.relative_to(self.root)))
        return sorted(files)

    def tool_search_grep(self, keyword: str) -> str:
        results = []
        for rel_path in self.list_all_files():
            p = self.root / rel_path
            try:
                lines = p.read_text(encoding='utf-8').splitlines()
                for idx, line in enumerate(lines, 1):
                    if keyword.lower() in line.lower():
                        results.append(f"{rel_path}:{idx} | {line.strip()}")
            except Exception:
                continue
        return "\n".join(results) if results else f"No matches found for keyword: '{keyword}'"

    def tool_read_file(self, rel_path: str) -> str:
        p = self.root / rel_path
        if not p.exists(): return f"Error: File '{rel_path}' does not exist."
        try:
            return f"--- FILE: {rel_path} ---\n" + p.read_text(encoding='utf-8')
        except Exception as e:
            return f"Error reading file: {str(e)}"

    def tool_write_file(self, rel_path: str, content: str) -> str:
        p = self.root / rel_path
        p.parent.mkdir(parents=True, exist_ok=True)
        try:
            p.write_text(content, encoding='utf-8')
            return f"Successfully wrote file: {rel_path}"
        except Exception as e:
            return f"Error writing file: {str(e)}"

    def tool_patch_file(self, rel_path: str, search_block: str, replace_block: str) -> str:
        p = self.root / rel_path
        if not p.exists(): return f"Error: File '{rel_path}' does not exist."
        try:
            content = p.read_text(encoding='utf-8')
            if search_block not in content:
                return f"Error: Could not locate exact search block pattern inside {rel_path}."
            new_content = content.replace(search_block, replace_block, 1)
            p.write_text(new_content, encoding='utf-8')
            return f"Successfully patched: {rel_path}"
        except Exception as e:
            return f"Patch failed: {str(e)}"


# ==================== ORCHESTRATION LOOP ====================

class AgentRunner:
    def __init__(self, state: AppState):
        self.state = state
        self.workspace: Optional[AgentWorkspace] = None
        if state.current_workspace:
            self.workspace = AgentWorkspace(state.current_workspace)

    def execute_prompt(self, user_instruction: str):
        if not self.state.hf_token:
            print("[ERROR] Missing Hugging Face API key. Use command: 'token <your_key>'")
            return
        if not self.workspace:
            print("[ERROR] No workspace loaded. Use command: 'workspace <path>'")
            return

        pre_prompt_snapshot = InvisibleVC.capture_snapshot(self.workspace.root)
        files_list = self.workspace.list_all_files()

        system_prompt = f"""You are an elite autonomous software engineer with full workspace modification tools.
Your root workspace contains these files: {files_list}

You interact with the user and apply modifications strictly using specific tags.

AVAILABLE COMMANDS & TOOLS:
1. Send a direct status message or question to the user: <show_message>text here</show_message>
2. Close your loop because the entire execution task is fully complete: <finish_task reasoning="text here" />
3. Search code patterns: <search_grep keyword="text_to_find" />
4. Read code file content: <read_file path="filename.py" />
5. Create/Overwrite entire files: <write_file path="filename.py">content here</write_file>
6. Edit targeted logic blocks: <patch_file path="filename.py"><search>old code</search><replace>new code</replace></patch_file>

CRITICAL RULES:
- Output exactly ONE tag command action per turn round.
- Use <show_message> when you want to report progress, describe what you see, or ask for input. This pauses the engine.
- Use <finish_task /> when you have completed a change or are done implementing code adjustments.
- If an operation fails, analyze the reason and adjust your approach. Do not loop blindly on errors.
"""

        task_completed = False
        history_context_feed = f"Instruction: {user_instruction}"

        for cycle in range(1, 8):
            print(f"\n--- Execution Round #{cycle} ---")
            print(f"[INFO] Routing token call to target engine model context...")

            payload = {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": history_context_feed}
                ],
                "model": f"{self.state.model}:fastest",
                "stream": False,
                "max_tokens": 2048,
                "temperature": 0.1
            }
            url = "https://router.huggingface.co/v1/chat/completions"
            headers = {"Authorization": f"Bearer {self.state.hf_token}", "Content-Type": "application/json"}

            try:
                res = requests.post(url, json=payload, headers=headers, timeout=45)
                if res.status_code != 200:
                    print(f"[API ERROR] HTTP Status {res.status_code}: {res.text}")
                    break

                res_json = res.json()
                text = res_json["choices"][0]["message"]["content"].strip()

                tool_executed = False

                # 1. User Message Command -> PAUSES AND BREAKS LOOP IMMEDIATELY
                msg_match = re.search(r'<show_message>(.*?)</show_message>', text, re.DOTALL)
                if msg_match:
                    print(f"\n[AGENT MESSAGE]\n{msg_match.group(1).strip()}")
                    # Save current spot in internal run data to resume smoothly on next prompt
                    task_completed = True
                    break

                # 2. Finish Task Command
                finish_match = re.search(r'<finish_task\s+reasoning=["\'](.*?)["\']\s*/>', text)
                if finish_match and not tool_executed:
                    print(f"[INFO] Agent finalized loop session. Reason: {finish_match.group(1)}")
                    task_completed = True
                    break

                # 3. Search Grep
                sg_match = re.search(r'<search_grep\s+keyword=["\'](.*?)["\']\s*/>', text)
                if sg_match and not tool_executed:
                    kw = sg_match.group(1)
                    print(f"[TOOL USE] SEARCH_GREP -> keyword: '{kw}'")
                    out = self.workspace.tool_search_grep(kw)
                    history_context_feed += f"\n[Tool Output (search_grep keyword='{kw}')]:\n{out}"
                    tool_executed = True

                # 4. Read File
                rf_match = re.search(r'<read_file\s+path=["\'](.*?)["\']\s*/>', text)
                if rf_match and not tool_executed:
                    path = rf_match.group(1)
                    print(f"[TOOL USE] READ_FILE -> loading path: '{path}'")
                    out = self.workspace.tool_read_file(path)
                    history_context_feed += f"\n[Tool Output (read_file path='{path}')]:\n{out}"
                    tool_executed = True

                # 5. Write File
                wf_match = re.search(r'<write_file\s+path=["\'](.*?)["\']>(.*?)</write_file>', text, re.DOTALL)
                if wf_match and not tool_executed:
                    path, data = wf_match.group(1), wf_match.group(2)
                    print(f"[TOOL USE] WRITE_FILE -> payload build: '{path}'")
                    out = self.workspace.tool_write_file(path, data.strip())
                    print(f"[TOOL STATUS] {out}")
                    history_context_feed += f"\n[Tool Output]: {out}"
                    tool_executed = True

                # 6. Patch File
                pf_match = re.search(r'<patch_file\s+path=["\'](.*?)["\']\s*>(.*?)</patch_file>', text, re.DOTALL)
                if pf_match and not tool_executed:
                    path, inner = pf_match.group(1), pf_match.group(2)
                    s_match = re.search(r'<search>(.*?)</search>', inner, re.DOTALL)
                    r_match = re.search(r'<replace>(.*?)</replace>', inner, re.DOTALL)
                    if s_match and r_match:
                        print(f"[TOOL USE] PATCH_FILE -> structural match update on: '{path}'")
                        out = self.workspace.tool_patch_file(path, s_match.group(1), r_match.group(1))
                        print(f"[TOOL STATUS] {out}")
                        history_context_feed += f"\n[Tool Output]: {out}"
                        tool_executed = True

                if not tool_executed:
                    print(f"\n[AGENT RESPONSE]\n{text}")
                    break

            except Exception as e:
                print(f"[ENGINE ERROR] Stack processing interruption: {e}")
                break
        else:
            print("\n[GUARD] Agent operation loop runtime hit terminal bounds protection block.")
            task_completed = True

        if task_completed or cycle > 1:
            self.state.prompt_history.append({
                "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "prompt": user_instruction,
                "snapshot": pre_prompt_snapshot
            })
        print("\n--- Session Cycle Terminal Processing State Finalized ---")


# ==================== MAIN INTERACTIVE UX ====================

def main():
    config_file = Path(".agent_internal_config.json")
    state = AppState()

    if config_file.exists():
        try:
            data = json.load(config_file.open('r'))
            state.hf_token = data.get("hf_token", "")
            state.model = data.get("model", "Qwen/Qwen2.5-Coder-32B-Instruct")
            state.current_workspace = data.get("current_workspace", "")
            state.prompt_history = data.get("prompt_history", [])
        except Exception:
            pass

    runner = AgentRunner(state)

    print("=================================================================")
    print("Agentic Workspace Infrastructure Control Console")
    print("=================================================================")
    print("  token <key>       - Save Hugging Face API key credentials")
    print("  workspace <dir>   - Mount project folder workspace")
    print("  undo              - Review prompt logs and revert mistakes entirely")
    print("  exit              - Terminate shell execution")
    print("=================================================================")

    if state.current_workspace:
        print(f"Active Directory Workspace Target: {Path(state.current_workspace).resolve()}")

    while True:
        try:
            ws_prefix = f"[{Path(state.current_workspace).name}]" if state.current_workspace else "[_]"
            cmd_in = input(f"\n{ws_prefix} Prompt > ").strip()
            if not cmd_in: continue

            if cmd_in.lower() == 'exit':
                print("Session terminated.")
                break

            parts = cmd_in.split(maxsplit=1)
            base_cmd = parts[0].lower()
            args = parts[1] if len(parts) > 1 else ""

            if base_cmd == 'token':
                state.hf_token = args
                print("Access credentials updated successfully.")
            elif base_cmd == 'workspace':
                sanitized_path = args.strip('"').strip("'").replace('\\', '/')
                state.current_workspace = sanitized_path
                runner.workspace = AgentWorkspace(sanitized_path)
                print(f"Mounted folder directory configuration: {runner.workspace.root}")
            elif base_cmd == 'undo':
                if not state.prompt_history:
                    print("Prompt history trace log is empty.")
                    continue

                print("\nPrompt History Index Logs:")
                for idx, record in enumerate(state.prompt_history, 1):
                    print(f"  [{idx}] {record['timestamp']} -> \"{record['prompt'][:60]}...\"")

                selection = input("\nEnter index number to execute rollback recovery (or Enter to cancel): ").strip()
                if not selection.isdigit() or int(selection) < 1 or int(selection) > len(state.prompt_history):
                    print("Rollback selection canceled.")
                    continue

                chosen_record = state.prompt_history[int(selection) - 1]
                if runner.workspace:
                    InvisibleVC.restore_snapshot(runner.workspace.root, chosen_record["snapshot"])
                    state.prompt_history = state.prompt_history[:int(selection) - 1]
                    print(f"Directory reverted successfully to point prior to prompt: \"{chosen_record['prompt']}\"")
                else:
                    print("Workspace reference error.")
            else:
                runner.execute_prompt(cmd_in)

        except (KeyboardInterrupt, EOFError):
            print("\nSession offline.")
            break
        finally:
            with open(config_file, 'w') as f:
                json.dump(asdict(state), f, indent=2)


if __name__ == "__main__":
    main()#!/usr/bin/env python3
import os
import sys
import json
import re
import fnmatch
import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict, field
import requests

# ==================== CONFIGURATION & STATE ====================

@dataclass
class AppState:
    hf_token: str = ""
    model: str = "Qwen/Qwen2.5-Coder-32B-Instruct"
    current_workspace: str = ""
    prompt_history: List[Dict[str, Any]] = field(default_factory=list)

class InvisibleVC:
    @staticmethod
    def capture_snapshot(workspace: Path) -> List[Dict[str, str]]:
        snapshot = []
        ignore_patterns = [".agent_internal*", "*.json", "__pycache__*", ".*"]
        for p in workspace.rglob("*"):
            if p.is_file():
                rel_str = str(p.relative_to(workspace))
                if any(fnmatch.fnmatch(rel_str, pat) or fnmatch.fnmatch(p.name, pat) for pat in ignore_patterns):
                    continue
                try:
                    snapshot.append({
                        "rel_path": rel_str,
                        "content": p.read_text(encoding='utf-8', errors='ignore')
                    })
                except Exception:
                    pass
        return snapshot

    @staticmethod
    def restore_snapshot(workspace: Path, snapshot_files: List[Dict[str, str]]):
        ignore_patterns = [".agent_internal*", "*.json", "__pycache__*", ".*"]
        for p in list(workspace.rglob("*")):
            if p.is_file():
                rel_str = str(p.relative_to(workspace))
                if not any(fnmatch.fnmatch(rel_str, pat) or fnmatch.fnmatch(p.name, pat) for pat in ignore_patterns):
                    try: p.unlink()
                    except Exception: pass

        for file_data in snapshot_files:
            target_path = workspace / file_data["rel_path"]
            target_path.parent.mkdir(parents=True, exist_ok=True)
            target_path.write_text(file_data["content"], encoding='utf-8')

# ==================== ENGINE & TOOLS ====================

class AgentWorkspace:
    def __init__(self, root_path: str):
        self.root = Path(root_path).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.ignore_patterns = [".agent_internal*", "*.json", "__pycache__*", ".*"]

    def _should_ignore(self, path: Path) -> bool:
        rel_str = str(path.relative_to(self.root))
        return any(fnmatch.fnmatch(rel_str, pat) or fnmatch.fnmatch(path.name, pat) for pat in self.ignore_patterns)

    def list_all_files(self) -> List[str]:
        files = []
        for p in self.root.rglob("*"):
            if p.is_file() and not self._should_ignore(p):
                files.append(str(p.relative_to(self.root)))
        return sorted(files)

    def tool_search_grep(self, keyword: str) -> str:
        results = []
        for rel_path in self.list_all_files():
            p = self.root / rel_path
            try:
                lines = p.read_text(encoding='utf-8').splitlines()
                for idx, line in enumerate(lines, 1):
                    if keyword.lower() in line.lower():
                        results.append(f"{rel_path}:{idx} | {line.strip()}")
            except Exception:
                continue
        return "\n".join(results) if results else f"No matches found for keyword: '{keyword}'"

    def tool_read_file(self, rel_path: str) -> str:
        p = self.root / rel_path
        if not p.exists(): return f"Error: File '{rel_path}' does not exist."
        try: return f"--- FILE: {rel_path} ---\n" + p.read_text(encoding='utf-8')
        except Exception as e: return f"Error reading file: {str(e)}"

    def tool_write_file(self, rel_path: str, content: str) -> str:
        p = self.root / rel_path
        p.parent.mkdir(parents=True, exist_ok=True)
        try:
            p.write_text(content, encoding='utf-8')
            return f"Successfully wrote file: {rel_path}"
        except Exception as e: return f"Error writing file: {str(e)}"

    def tool_patch_file(self, rel_path: str, search_block: str, replace_block: str) -> str:
        p = self.root / rel_path
        if not p.exists(): return f"Error: File '{rel_path}' does not exist."
        try:
            content = p.read_text(encoding='utf-8')
            if search_block not in content:
                return f"Error: Could not locate exact search block pattern inside {rel_path}."
            new_content = content.replace(search_block, replace_block, 1)
            p.write_text(new_content, encoding='utf-8')
            return f"Successfully patched: {rel_path}"
        except Exception as e: return f"Patch failed: {str(e)}"

# ==================== ORCHESTRATION LOOP ====================

class AgentRunner:
    def __init__(self, state: AppState):
        self.state = state
        self.workspace: Optional[AgentWorkspace] = None
        if state.current_workspace:
            self.workspace = AgentWorkspace(state.current_workspace)

    def execute_prompt(self, user_instruction: str):
        if not self.state.hf_token:
            print("[ERROR] Missing Hugging Face API key. Use command: 'token <your_key>'")
            return
        if not self.workspace:
            print("[ERROR] No workspace loaded. Use command: 'workspace <path>'")
            return

        pre_prompt_snapshot = InvisibleVC.capture_snapshot(self.workspace.root)
        files_list = self.workspace.list_all_files()

        system_prompt = f"""You are an elite autonomous software engineer with full workspace modification tools.
Your root workspace contains these files: {files_list}

You interact with the user and apply modifications strictly using specific tags.

AVAILABLE COMMANDS & TOOLS:
1. Send a direct status message or question to the user: <show_message>text here</show_message>
2. Close your loop because the entire execution task is fully complete: <finish_task reasoning="text here" />
3. Search code patterns: <search_grep keyword="text_to_find" />
4. Read code file content: <read_file path="filename.py" />
5. Create/Overwrite entire files: <write_file path="filename.py">content here</write_file>
6. Edit targeted logic blocks: <patch_file path="filename.py"><search>old code</search><replace>new code</replace></patch_file>

CRITICAL RULES:
- Output exactly ONE tag command action per turn round.
- Use <show_message> when you want to report progress, describe what you see, or ask for input. This pauses the engine.
- Use <finish_task /> when you have completed a change or are done implementing code adjustments.
- If an operation fails, analyze the reason and adjust your approach. Do not loop blindly on errors.
"""

        task_completed = False
        history_context_feed = f"Instruction: {user_instruction}"

        for cycle in range(1, 8):
            print(f"\n--- Execution Round #{cycle} ---")
            print(f"[INFO] Routing token call to target engine model context...")

            payload = {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": history_context_feed}
                ],
                "model": f"{self.state.model}:fastest",
                "stream": False,
                "max_tokens": 2048,
                "temperature": 0.1
            }
            url = "https://router.huggingface.co/v1/chat/completions"
            headers = {"Authorization": f"Bearer {self.state.hf_token}", "Content-Type": "application/json"}

            try:
                res = requests.post(url, json=payload, headers=headers, timeout=45)
                if res.status_code != 200:
                    print(f"[API ERROR] HTTP Status {res.status_code}: {res.text}")
                    break

                res_json = res.json()
                text = res_json["choices"][0]["message"]["content"].strip()

                tool_executed = False

                # 1. User Message Command -> PAUSES AND BREAKS LOOP IMMEDIATELY
                msg_match = re.search(r'<show_message>(.*?)</show_message>', text, re.DOTALL)
                if msg_match:
                    print(f"\n[AGENT MESSAGE]\n{msg_match.group(1).strip()}")
                    # Save current spot in internal run data to resume smoothly on next prompt
                    task_completed = True
                    break

                # 2. Finish Task Command
                finish_match = re.search(r'<finish_task\s+reasoning=["\'](.*?)["\']\s*/>', text)
                if finish_match and not tool_executed:
                    print(f"[INFO] Agent finalized loop session. Reason: {finish_match.group(1)}")
                    task_completed = True
                    break

                # 3. Search Grep
                sg_match = re.search(r'<search_grep\s+keyword=["\'](.*?)["\']\s*/>', text)
                if sg_match and not tool_executed:
                    kw = sg_match.group(1)
                    print(f"[TOOL USE] SEARCH_GREP -> keyword: '{kw}'")
                    out = self.workspace.tool_search_grep(kw)
                    history_context_feed += f"\n[Tool Output (search_grep keyword='{kw}')]:\n{out}"
                    tool_executed = True

                # 4. Read File
                rf_match = re.search(r'<read_file\s+path=["\'](.*?)["\']\s*/>', text)
                if rf_match and not tool_executed:
                    path = rf_match.group(1)
                    print(f"[TOOL USE] READ_FILE -> loading path: '{path}'")
                    out = self.workspace.tool_read_file(path)
                    history_context_feed += f"\n[Tool Output (read_file path='{path}')]:\n{out}"
                    tool_executed = True

                # 5. Write File
                wf_match = re.search(r'<write_file\s+path=["\'](.*?)["\']>(.*?)</write_file>', text, re.DOTALL)
                if wf_match and not tool_executed:
                    path, data = wf_match.group(1), wf_match.group(2)
                    print(f"[TOOL USE] WRITE_FILE -> payload build: '{path}'")
                    out = self.workspace.tool_write_file(path, data.strip())
                    print(f"[TOOL STATUS] {out}")
                    history_context_feed += f"\n[Tool Output]: {out}"
                    tool_executed = True

                # 6. Patch File
                pf_match = re.search(r'<patch_file\s+path=["\'](.*?)["\']\s*>(.*?)</patch_file>', text, re.DOTALL)
                if pf_match and not tool_executed:
                    path, inner = pf_match.group(1), pf_match.group(2)
                    s_match = re.search(r'<search>(.*?)</search>', inner, re.DOTALL)
                    r_match = re.search(r'<replace>(.*?)</replace>', inner, re.DOTALL)
                    if s_match and r_match:
                        print(f"[TOOL USE] PATCH_FILE -> structural match update on: '{path}'")
                        out = self.workspace.tool_patch_file(path, s_match.group(1), r_match.group(1))
                        print(f"[TOOL STATUS] {out}")
                        history_context_feed += f"\n[Tool Output]: {out}"
                        tool_executed = True

                if not tool_executed:
                    print(f"\n[AGENT RESPONSE]\n{text}")
                    break

            except Exception as e:
                print(f"[ENGINE ERROR] Stack processing interruption: {e}")
                break
        else:
            print("\n[GUARD] Agent operation loop runtime hit terminal bounds protection block.")
            task_completed = True

        if task_completed or cycle > 1:
            self.state.prompt_history.append({
                "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "prompt": user_instruction,
                "snapshot": pre_prompt_snapshot
            })
        print("\n--- Session Cycle Terminal Processing State Finalized ---")

# ==================== MAIN INTERACTIVE UX ====================

def main():
    config_file = Path(".agent_internal_config.json")
    state = AppState()

    if config_file.exists():
        try:
            data = json.load(config_file.open('r'))
            state.hf_token = data.get("hf_token", "")
            state.model = data.get("model", "Qwen/Qwen2.5-Coder-32B-Instruct")
            state.current_workspace = data.get("current_workspace", "")
            state.prompt_history = data.get("prompt_history", [])
        except Exception: pass

    runner = AgentRunner(state)

    print("=================================================================")
    print("Agentic Workspace Infrastructure Control Console")
    print("=================================================================")
    print("  token <key>       - Save Hugging Face API key credentials")
    print("  workspace <dir>   - Mount project folder workspace")
    print("  undo              - Review prompt logs and revert mistakes entirely")
    print("  exit              - Terminate shell execution")
    print("=================================================================")

    if state.current_workspace:
        print(f"Active Directory Workspace Target: {Path(state.current_workspace).resolve()}")

    while True:
        try:
            ws_prefix = f"[{Path(state.current_workspace).name}]" if state.current_workspace else "[_]"
            cmd_in = input(f"\n{ws_prefix} Prompt > ").strip()
            if not cmd_in: continue

            if cmd_in.lower() == 'exit':
                print("Session terminated.")
                break

            parts = cmd_in.split(maxsplit=1)
            base_cmd = parts[0].lower()
            args = parts[1] if len(parts) > 1 else ""

            if base_cmd == 'token':
                state.hf_token = args
                print("Access credentials updated successfully.")
            elif base_cmd == 'workspace':
                sanitized_path = args.strip('"').strip("'").replace('\\', '/')
                state.current_workspace = sanitized_path
                runner.workspace = AgentWorkspace(sanitized_path)
                print(f"Mounted folder directory configuration: {runner.workspace.root}")
            elif base_cmd == 'undo':
                if not state.prompt_history:
                    print("Prompt history trace log is empty.")
                    continue

                print("\nPrompt History Index Logs:")
                for idx, record in enumerate(state.prompt_history, 1):
                    print(f"  [{idx}] {record['timestamp']} -> \"{record['prompt'][:60]}...\"")

                selection = input("\nEnter index number to execute rollback recovery (or Enter to cancel): ").strip()
                if not selection.isdigit() or int(selection) < 1 or int(selection) > len(state.prompt_history):
                    print("Rollback selection canceled.")
                    continue

                chosen_record = state.prompt_history[int(selection) - 1]
                if runner.workspace:
                    InvisibleVC.restore_snapshot(runner.workspace.root, chosen_record["snapshot"])
                    state.prompt_history = state.prompt_history[:int(selection) - 1]
                    print(f"Directory reverted successfully to point prior to prompt: \"{chosen_record['prompt']}\"")
                else:
                    print("Workspace reference error.")
            else:
                runner.execute_prompt(cmd_in)

        except (KeyboardInterrupt, EOFError):
            print("\nSession offline.")
            break
        finally:
            with open(config_file, 'w') as f:
                json.dump(asdict(state), f, indent=2)

if __name__ == "__main__":
    main()