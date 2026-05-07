# Contributing

## Adding a new skill

1. Create a folder under `.assistant/skills/{skill-name}`.
2. Add `SKILL.md` with valid frontmatter.
3. Keep the skill focused.
4. Add at least two example prompts.
5. Add a routing test if the skill should be selected by `databricks-eval-audit`.
6. Run `python scripts/validate_skill_repo.py`.

## Review checklist

- Is the skill name lowercase and hyphenated?
- Is the description third-person and routing-friendly?
- Does the skill avoid duplicating upstream AI Dev Kit or MLflow docs?
- Does it include do's and don'ts?
- Does it recommend the right Databricks-native primitives?
- Does it include human review or calibration where risk is high?
- Does it avoid customer-specific data?
