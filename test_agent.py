"""End-to-end agent test with rollout logging to OpenReward."""
import json
import os

from openai import OpenAI
from openreward import OpenReward

or_client = OpenReward()
oai_client = OpenAI()

ENV_NAME = "GeneralReasoning/FeatureBench"
SPLIT = "lite"
MODEL = "o4-mini"

environment = or_client.environments.get(name=ENV_NAME)
tasks = environment.list_tasks(split=SPLIT)
tools = environment.list_tools(format="openai")

task = tasks[0]
instance_id = task.task_spec["instance_id"]
print(f"Task: {instance_id}")
print(f"Repo: {task.task_spec['repo']}")

rollout = or_client.rollout.create(
    run_name="featurebench_test",
    rollout_name=f"test_{instance_id}",
    environment=ENV_NAME,
    split=SPLIT,
    task_spec=task.task_spec,
)

with environment.session(
    task=task,
    secrets={
        "api_key": os.getenv("OPENREWARD_API_KEY"),
    },
) as session:
    prompt = session.get_prompt()
    input_list = [{"role": "user", "content": prompt[0].text}]
    rollout.log_openai_response(input_list[0])
    finished = False
    step = 0

    while not finished:
        step += 1
        print(f"\n--- Step {step} ---")

        response = oai_client.responses.create(
            model=MODEL,
            tools=tools,
            input=input_list,
            reasoning={"effort": "high", "summary": "auto"},
        )
        rollout.log_openai_response(response)
        input_list += response.output

        for item in response.output:
            if item.type == "function_call":
                tool_result = session.call_tool(
                    item.name, json.loads(str(item.arguments))
                )

                reward = tool_result.reward
                finished = tool_result.finished

                tool_output = {
                    "type": "function_call_output",
                    "call_id": item.call_id,
                    "output": json.dumps({"result": tool_result.blocks[0].text}),
                }
                input_list.append(tool_output)
                rollout.log_openai_response(
                    tool_output, reward=reward, is_finished=finished
                )

                if finished:
                    print(f"\nFinished! Reward: {reward}")
                    break

or_client.rollout.close()
