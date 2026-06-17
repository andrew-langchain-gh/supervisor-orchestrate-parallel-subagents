
Your task is to explore whether a certain architectural pattern using deep agents.

The pattern is as follows:
- one supervisor agent
- the supervisor delegates to 3 subagents: A, B, C
- the supervisor takes in a natural language problem statement from the user and decomposes the problem
- the constraint is this: subagent A must run before subagents B and C. After subagent A is finished, subagents B and C must run in parallel. Subagents B and C NEVER run before subagent A.

To make this concrete we can use a real-world example. The agent will be a travel planner. The supervisor takes in a vacation description from the user. 
Subagent A will check the calendar for free dates; we can name subagent A the calender subagent. Then, only after the calendar subagent has found available
dates, the supervisor will take the available dates from subagent A and call subagents B and C in parallel. Name subagent B the hotel booker and subagent C the flight booker. 




