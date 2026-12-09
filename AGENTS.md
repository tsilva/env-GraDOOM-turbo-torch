## Product Specifications

When specifications exist, use `$private-skills_specs-author` for substantive work and
specification changes. Follow its shared read/reuse cadence, provisional-scenario
guidance, proportional detail, decision-based approval, and closing intent check.
The maintained procedure is `/Users/tsilva/.agents/skills/private-skills_specs-author/SKILL.md`.

## Agent skills

### Issue tracker

Issues and specs are tracked in GitHub Issues for `tsilva/env-GraDOOM-turbo-torch`. See `docs/agents/issue-tracker.md`.

### Triage labels

Use the canonical `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, and `wontfix` labels. See `docs/agents/triage-labels.md`.

### Domain docs

Use a single-context layout with `CONTEXT.md` at the repository root and system-wide ADRs under `docs/adr/`. See `docs/agents/domain.md`.

## Shared release procedure

The project `gradoom-torch_build-release` skill composes `$private-skills_release-workflow` from
`/Users/tsilva/.agents/skills/private-skills_release-workflow/SKILL.md`.
Read both for release work; keep project commands, version policy, artifact
requirements, and approval gates in the project adapter.

## Release builds

Use the repository `$gradoom-torch_build-release` skill. Normal validation and publication
builds run only in GitHub Actions; local preparation handles metadata and Git.
