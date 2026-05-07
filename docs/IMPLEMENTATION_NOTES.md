# Implementation Notes

## Why skills are flat

This repo intentionally places every skill directly under `.assistant/skills/`. Some skill loaders discover only direct child folders with `SKILL.md`; flat layout avoids compatibility issues.

## Why upstream skills are not copied

The goal is composition, not forking. AI Dev Kit and MLflow skills should be installed from their own sources. This repo adds eval-specific policy, routing, and domain strategies.

## Expected upstream skill families

When available, the meta-skill should prefer upstream skills for:

- Databricks workspace setup and platform implementation
- MLflow tracing and evaluation code
- MLflow trace analysis and GenAI debugging
- Agent Bricks implementation mechanics

This repo owns:

- eval planning
- meta-routing
- failure taxonomy
- domain-specific strategy
- release gate logic
- human feedback calibration patterns
