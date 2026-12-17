# Releases and rollbacks

## Freeze window
Production deployments are paused from Friday 17:00 UTC until Monday 08:00 UTC. The incident commander may approve an emergency deployment if the incident ticket records the exception.

## Canary
A canary deployment sends 5% of production traffic to the new version for 20 minutes. Halt the rollout if the error rate rises above 2% for three consecutive minutes.

## Rollback
Application rollback restores the previous deployment image. If a release changed the database schema, the database owner must confirm that the previous application version works with the new schema before rollback.
