# Protect main (do once, as repo owner)
1. Repo > Settings > Branches > Add branch protection rule (or Rules > Rulesets > New branch ruleset).
2. Branch name pattern: main
3. Tick "Require a pull request before merging".
4. Set "Required approvals" to 1.
5. Tick "Dismiss stale approvals when new commits are pushed" (optional).
6. Tick "Do not allow bypassing the above settings" if you want it applied to you too.
7. Save.
Note: private repos on a free plan may not support branch protection. Then the rule is by agreement only.
Add teammates: Settings > Collaborators > Add people.

