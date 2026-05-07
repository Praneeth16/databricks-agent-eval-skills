# Example User Requests

Use these prompts to smoke-test the repo.

## Broad routing

> We built an Agent Bricks workflow for retail operations. It uses Genie for sales questions, a Knowledge Assistant for SOPs, and MCP tools for ticket creation. How should we evaluate it?

## Retrieval

> Our document QA agent answers with citations, but the cited sections do not actually support the answer.

## Tool calling

> The agent created a ticket in the wrong queue. We need to evaluate tool calling before production.

## Supervisor Agent

> The supervisor keeps calling both Genie and Knowledge Assistant even when only one is needed.

## Production monitoring

> The agent is live. How do we monitor quality and turn failures into regression tests?

## Release gates

> We changed the retriever and model. What should block the release?
