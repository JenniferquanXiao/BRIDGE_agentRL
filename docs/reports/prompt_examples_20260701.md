# Prompt Examples From Baseline Trajectory Dumps

Snapshot: 2026-07-01 JST.

These examples are copied from the `input` field in the baseline trajectory JSONL dumps. The `input` field is the full prompt sent to the policy model; the model continuation is stored separately in the `output` field of the same JSONL row.

## Search-R1 / VT-Search

Source:

`/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_baseline/trajectory_dumps/search-r1-7b-full1005-8h100-wandb-tsubame_8027185/validation/0.jsonl`

Metadata:

```json
{"step": 0, "score": 0.0, "reward": 0.0, "traj_stop_reason": "tool_signaled_done"}
```

Prompt:

~~~text
system
You are a helpful and harmless assistant.
user
Answer the given question. You must conduct reasoning inside <think> and </think> first every time you get new information. After reasoning, if you find you lack some knowledge, you can call a search engine by <search> query </search> and it will return the top searched results between <information> and </information>. You can search as many times as your want. If you find no further external knowledge needed, you can directly provide the answer inside <answer> and </answer>, without detailed illustrations. For example, <answer> Beijing </answer>. Question: who got the first nobel prize in physics?
assistant

~~~

## VT-DeepSearch

Source:

`/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_repro/trajectory_dumps/deepsearch-qwen3-8b-official100-nodef2-8h100-wandb-tsubame_8033338/rollout/1.jsonl`

Metadata:

```json
{"step": 1, "score": 0.1, "accuracy": 0.0, "traj_stop_reason": "model_chose_to_finish_with_empty_response"}
```

Prompt:

~~~text
<|im_start|>system
You are a helpful assistant that can solve the given question step by step with the help of the wikipedia search tool and python interpreter tool. Given a question, you need to first think about the reasoning process in the mind and then provide the answer. During thinking, you can invoke the wikipedia search tool to search and python interpreter tool to calculate the math problem for fact information about specific topics if needed. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags respectively, and the search query and result are enclosed within <search> </search> and <result> </result> tags respectively. For example, <think> This is the reasoning process. </think> <search> search query here </search> <result> search result here </result> <think> This is the reasoning process. </think> <python> python code here </python> <result> python interpreter result here </result> <think> This is the reasoning process. </think> <answer> The final answer is \[ \boxed{answer here} \] </answer>. In the last part of the answer, the final exact answer is enclosed within \boxed{} with latex format.<|im_end|>
<|im_start|>user
What day, month, and year was Aniello Formisano, an Italian politician and lawyer, born?<|im_end|>
<|im_start|>assistant

~~~

## VT-SQL

Source:

`/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/skysql_repro/trajectory_dumps/skysql-qwen25-coder-7b-official-nodef2-8h100-wandb-tsubame_8034476/rollout/1.jsonl`

Metadata:

```json
{"step": 1, "score": 1.0, "accuracy": 1.0, "traj_stop_reason": "model_chose_to_finish"}
```

Prompt:

~~~text
<|im_start|>system

Task Overview:
You are a data science expert. Below, you are provided with a database schema and a natural language question. Your task is to understand the schema and generate a valid SQL query to answer the question within limited turns. You should breakdown the problem, draft your reasoning process, and generate the solution.

Database Engine:
SQLite

Database Schema:
{db_details}
This schema describes the database's structure, including tables, columns, primary keys, foreign keys, and any relevant relationships or constraints.

External Knowledge:
{external_knowledge}

Question:
{question}

Instructions:
- Make sure you only output the information that is asked in the question. If the question asks for a specific column, make sure to only include that column in the SELECT clause, nothing more.
- The generated query should return all of the information asked in the question without any missing or extra information.
- Before generating the final SQL query, please think through the steps of how to write the query. It should include detailed considerations such as analisying questions, 
summarizing relevant findings, brainstorming new ideas, verifying the accuracy of the current steps, refining any errors, thinking of how to call SQL tools, and revisiting previous steps.


Format:
- Conduct thinking inside <think>...</think> blocks every time you get new observation or information. 
- You can use SQL tool written within a single <sql>your sql</sql> block to explore or verify. SQL tool output will be shown as dataframe inside <observation>...</observation>. Based on this observation, you can think again and refine.
- The returned dataframe will be truncated in 50 rows if observation is too long. 
- If you find no further exploration is needed or reaches max turns, you MUST directly provide the final SQL query solution inside <solution>...</solution>. 

------------------------ START OF EXAMPLE ------------------------
Question: how many pigs are in the farm? 
    Database Schema:
    Table: animals
    - id (INTEGER, PRIMARY KEY)
    - species (TEXT)
    - age (INTEGER)
    - name (TEXT)

<think>I am querying how many pigs are in the farm. I will begin by checking if the 'animals' table exists and contains entries with species = 'pig'.</think>
<sql>SELECT COUNT(*) FROM animals WHERE species = 'pig';</sql>
<observation>
+----------+
| COUNT(*) |
+----------+
|   12     |
+----------+
</observation>
<think>The result indicates that there are 12 pigs in the farm. Since the question asks for how many pigs, I can now output the final SQL as the solution.</think>
<solution>SELECT COUNT(*) FROM animals WHERE species = 'pig';</solution>
------------------------ END OF EXAMPLE ------------------------
<|im_end|>
<|im_start|>user
{db_details}:CREATE TABLE actor (
    Actor_ID number, -- example: [1, 2]
    Name text, -- example: ['Ray Meagher', 'Tom Oliver']
    Musical_ID number, -- example: [1, 2]
    `Character` text, -- example: ['Alf Stewart', 'Lou Carpenter']
    Duration text, -- example: ['1988—', '1988, 1992—']
    age number, -- example: [26, 22]
    PRIMARY KEY (Actor_ID),
    CONSTRAINT fk_actor_musical_id FOREIGN KEY (Musical_ID) REFERENCES actor (Actor_ID)
);

CREATE TABLE musical (
    Musical_ID number, -- example: [1, 2]
    Name text, -- example: ['The Phantom of the Opera', 'Les Misérables']
    `Year` number, -- example: [1986]
    Award text, -- example: ['Tony Award', 'Drama Desk Award']
    Nominee text, -- example: ['Bob Fosse', 'Cleavant Derricks']
    PRIMARY KEY (Musical_ID)
);;
 {external_knowledge}: ;
 {question}: Show names of musicals which have at least three actors.<|im_end|>
<|im_start|>assistant

~~~
