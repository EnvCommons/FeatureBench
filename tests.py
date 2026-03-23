"""Smoke test: verify reward=0 before patch, reward=1 after gold patch.

Usage:
    python tests.py
    python tests.py --index 0
    python tests.py --split lite --index 0
"""
import argparse
import base64
import os

from openreward import OpenReward

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--split", default="lite", help="Split to test (default: lite)")
parser.add_argument("--index", type=int, default=0, help="Task index to test (default: 0)")
args = parser.parse_args()

or_client = OpenReward()
environment = or_client.environments.get(name="GeneralReasoning/FeatureBench")

tasks = environment.list_tasks(split=args.split)
task = tasks[args.index]
instance_id = task.task_spec["instance_id"]
gold_patch = task.task_spec["patch"]

print(f"=== Task {args.index}: {instance_id} ===")
print(f"Repo: {task.task_spec['repo']}")
print(f"Gold patch: {len(gold_patch)} chars")
print(f"F2P files: {task.task_spec['FAIL_TO_PASS']}")
print(f"P2P files: {len(task.task_spec['PASS_TO_PASS'])} files\n")

ok = True


def apply_patch(session, patch_bytes: str, label: str) -> bool:
    """Apply a patch via bash, with --3way fallback."""
    encoded = base64.b64encode(patch_bytes.encode("utf-8")).decode("ascii")
    result = session.call_tool("bash", {
        "command": f"echo '{encoded}' | base64 -d > /tmp/{label}.patch && git apply /tmp/{label}.patch",
        "description": f"Apply {label}",
    })
    text = result.blocks[0].text
    if "Exit code: 0" in text:
        return True
    result = session.call_tool("bash", {
        "command": f"git apply --3way /tmp/{label}.patch",
        "description": f"Apply {label} with --3way",
    })
    return "Exit code: 0" in result.blocks[0].text


# --- Phase 1: submit WITHOUT patch, expect reward=0 ---
print("=" * 60)
print("PHASE 1: Submit without fix (expect reward=0)")
print("=" * 60)

with environment.session(
    task=task,
    secrets={"api_key": os.getenv("OPENREWARD_API_KEY")},
) as session:
    prompt = session.get_prompt()
    print(f"Prompt length: {len(prompt[0].text)} chars")

    result = session.call_tool("submit", {})
    print(result.blocks[0].text)
    pre_reward = result.reward
    print(f"\nReward: {pre_reward}")

    if pre_reward == 0.0:
        print("✓ Correctly fails before patch\n")
    else:
        print("✗ Should have failed before patch!\n")
        ok = False

# --- Phase 2: apply gold patch, then submit, expect reward=1 ---
print("=" * 60)
print("PHASE 2: Apply gold patch, then submit (expect reward=1)")
print("=" * 60)

with environment.session(
    task=task,
    secrets={"api_key": os.getenv("OPENREWARD_API_KEY")},
) as session:
    if not apply_patch(session, gold_patch, "gold"):
        print("✗ Failed to apply gold patch")
        ok = False

    result = session.call_tool("submit", {})
    print(result.blocks[0].text)
    post_reward = result.reward
    print(f"\nReward: {post_reward}")

    if post_reward == 1.0:
        print("✓ Gold patch passed!\n")
    else:
        print("✗ Gold patch did NOT pass\n")
        ok = False

# --- Summary ---
print("=" * 60)
if ok:
    print(f"✓ {instance_id}: reward 0→1 as expected")
else:
    print(f"✗ {instance_id}: UNEXPECTED (pre={pre_reward}, post={post_reward})")
