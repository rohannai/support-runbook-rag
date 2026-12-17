# Data and restoration

## Backups
Encrypted database snapshots run every six hours and are retained for 14 days. The database team tests restoration in a staging environment on the first Monday of each month.

## Support exports
Customer support exports expire after seven calendar days. The employee who requested the export must delete any local copy after the support case closes.

## Restore authorization
Before restoring production data, get written approval from the database owner and the duty manager. Restore into an isolated environment first and verify the row counts against the snapshot manifest.
