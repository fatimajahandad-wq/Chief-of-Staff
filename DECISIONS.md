# Architecture Decision Record — Personal Chief of Staff

## 1. Why Multi-Agent Instead of One Prompt? Name at least two exact failure modes you would hit if you stuffed calendar, expenses, replies, and spam filtering into a single agent.

As explained in the initial setting of the assignment, if all was tried to handle through a single prompt, the system would be vulnerable to attacks, make mistakes and wouldn't be efficient enough to do the right thing. 

To name two failures, one would be identifying prompt injections. A single prompt would ignore the real instructions if asked, as we discussed in class as well. The multi-agent approach is safer: a Python guardrail blocks the attack before any AI sees it, and even if a prompt manages to pass through, every agent only has its own limited tools and can only create drafts or pending items. 

Second would be cost efficiency. If one prompt handled the whole entire game, it would be calling expensive LLMs with every API key hit and we would be spending money on every incoming message. The multi-agent way saves this with a cheap router/supervisor call (about $0.00007 for a spam message, with no worker AI called).


## 2. Why This Architecture Pattern? Why is Supervisor / Router + HITL a better fit here than a linear sequential pipeline or a fully autonomous CrewAI chat team?

When we use a sequential linear pipeline, every step has to be executed first to reach the next one. In this scenario we would have to run a single message through all steps which is not the need in this case. 

The fully Autonomous Crew AI style Team would have been a fit if we had to maybe search through finding a solution and where every question coming in would be unique as in open ended which is again not the case here. 

The Supervisor/Router + HITL allows me to limit the responses to the fixed paths that are already defined for the case. One of our requirements is to be time bound and cost bound and therefore, we need to ensure everything is pin pointed so no extra time or money is spent. HITL lives at the end as email once sent cannot be reverted so we need to be 100% sure that the right answer is eventually going out.

## 3. Why LangGraph over CrewAI or a raw while loop?

A raw while loop needs to be manually written and I would have to keep a check even with AI on the side. So as we discussed in class, it would have been difficult to break if not programmed correctly and would have cost a lot of money as well then. 

For CrewAI, it would be difficult to hardcode as per my exact requirements that I had for this project and more work is done within the system. 

LangGraph gave me freedom to set things up in a flow that was required. Initially, a Python guardrail checks the message before any AI is used, then a small, cheap AI (gpt-4o-mini) picks the route, and the routing decision after it is Python based, so no expensive AI is used till actual work is needed. The 70% rule could be implemented and anything beyond gets routed to HITL.
Then the agents can retry when a tool rejects their input. Without a limit, a confused agent could retry forever and keep costing money. LangGraph stops it after 6 steps, and my code then sends the message to a human.
I got to explore how langsmith shows exact path for every call and you get to understand how the process went through.


## 4. Why These Exact Agents & Tool Boundaries? Justify why noise and human_escalation have no LLM calls, why the Supervisor has zero tools, and why the Reply Drafter cannot send emails.

**Noise and human_escalation have no LLM calls:**

When something coming is a spam (noise), our router/supervisor should be able to filter it out right there because there is no viable action required on it. Putting it through an LLM would just add to cost etc and eventually response would be same. Reason for putting in escalation is to ensure the system works even when open AI is down, so it acts as a fallback.

**Supervisor has zero tools**
Supervisor's role is to send the incoming query/message to the right agent only. It is not giving any tool to run on its own so that it doesn't respond as an action there and then. Since it is the point that handles all kind of messages in the program, it is a preventive measure to keep it at routing only so that if someone bypasses guardrails successfully, even then nothing is done and agents look into it. 

**Reply Drafter cannot send emails.**
HITL is there to prevent some harm happening at the end of the process. The Reply Drafter only has a tool to save drafts, and a human approves each one before it is sent. It's a security measure as well as an authentication that whatever goes out from the user is the right thing. 


## 5. Model Tiering & Cost Math: Why did you pair gpt-4o-mini for routing with gpt-4.1-mini for specialist workers? Using your actual token counts from LangSmith / pytest, calculate your real cost per workflow and compare it to what 10,000 messages would cost if every single node used a flagship model (gpt-4.1 at $2.00 / $8.00 per 1M tokens).

I used gpt-4o-mini for the router because routing is a simple job: read one message and pick one of five labels. At temperature 0 it got all 10 test messages right, so a bigger model would only add cost. The workers use gpt-4.1-mini because their job is harder: turning "Thursday" into a real date, picking the right currency, and writing a polite reply.

These are my real averages from the pytest evaluation (python -m app.cost_report):
![alt text](image.png)

Worked example (one calendar request): the router used 351 input / 26 output tokens on gpt-4o-mini, costing $0.0000683. The calendar agent used 378 / 81 on gpt-4.1-mini, costing $0.0002808. That's $0.000349 in total, which matches the cost my API returned. The same 729 / 107 tokens on gpt-4.1 would cost $0.002314.

For 10,000 messages: my average is $0.000231 per workflow, so $2.31. If every node used gpt-4.1, the average would be $0.001731, so $17.31. That makes my setup 7.5× cheaper.

The saving comes from two decisions, not one. The first is the cheaper models. The second is that noise and escalation never call a worker, so they cost about a fifth of the other messages. My test set has only 2 spam messages out of 10; a real inbox has far more, so in practice the saving would be bigger.

The whole 10-message evaluation cost $0.002081.

## 6. What Broke During Testing & How Observability Helped: Share one real bug, misroute, or latency spike you caught using LangSmith or pytest while building this, and explain what you changed to fix it. (Be honest—real debugging stories score full marks!)

While executing the whole process, I came across many issues that broke my testing and of course my AI helper worked me through it but it did help me learn about many new ways to look at things as well. What frustrated me through the process was when all tests worked once but still broke the next time. It was a new call for me that how systems/agents should be checked multiple times under multiple conditions. 

**The calendar agent asked a question instead of acting.** My first live evaluation got 100% routing accuracy but failed two tests: conflict detection, and the speed target (P95 7,276 ms against a 6,000 ms requirement). I printed the route each message took. Message 2 ("Are you free tomorrow at 10 AM?") went calendar_agent → check_availability → calendar_agent and ended with "You are not available at 10:00. Would you like me to check…". The agent saw the clash with the 09:45 stand-up and stopped to ask me. But nobody is there to answer, so nothing was drafted and the conflict was never flagged. It also cost an extra AI call. 

It was fixed in two places. In the prompt, I asked the agent to call check_availability and draft_calendar_event together and always draft; the draft tool already flags conflicts for a human to decide. Because a prompt is only a request, I also set tool_choice="required" in code, so a worker cannot reply with plain text. Message 2 went from 5,273 ms with nothing drafted to 3,061 ms with "CONFLICT with: Team stand-up & sprint planning". My LangSmith trace now shows a single calendar agent call.

**The speed test passed one day and failed the next.** This is where I almost gave up because I had worked hard to reach here and seemed like there was a big issue again. But with AI's help, I understood and learnt about the cold start problem. 

P95 was 5,233 ms, then 6,678 ms. The slowest message was always the first one: message 1 took 6,678 ms while message 2, on the exact same route, took 3,465 ms. I tested this in Swagger by sending the same request three times: 7,834, 3,619, then 3,101 ms. The server log showed the extra time was in the first router call. It was a cold start: the first request pays for loading libraries and opening connections. I added a warm-up when the server starts (builds the graph and sends a 1-token ping to each model, about $0.00002). P95 dropped to 3,279 ms, and 3,565 ms inside Docker.

There were many other bugs that came into notice from time to time while running things together that made me learn new things along the way.