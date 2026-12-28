from tf20 import report as root
PAIRS="""base-off direct-off
base-rest direct-off
base-nom direct-off
base-copy direct-off
base-yaw direct-off
base-noyaw direct-off
base-rest base-yaw
base-rest base-noyaw
base-rest base-noyaw base-yaw direct-off
base-core direct-off
base-rest base-copy
base-rest base-core
base-off base-rest
base-off base-nom
base-off base-rest base-nom direct-off
refresh-maint base-off
refresh-maint refresh-off
refresh-maint refresh-range
dual-maint forced-maint
dual-maint refresh-maint
dual-maint base-off
dual-rescue dual-maint
dual-rescue refresh-maint
dual-rescue base-off
dual-maint@dual-rescue dual-maint
dual-maint@dual-openonly dual-maint
dual-maint@dual-newonly dual-maint
dual-maint@dual-rescue dual-maint@dual-openonly dual-maint@dual-newonly dual-maint
refresh-pulse refresh-level
refresh-pulse refresh-maint
refresh-level refresh-maint
refresh-pulse refresh-pulse@refresh-disabled
refresh-level refresh-level@refresh-disabled
refresh-pulse refresh-pulse@refresh-level
refresh-level refresh-level@refresh-pulse"""
def report(base,planned):
    root.PAIRS=PAIRS
    root.CI_METRICS=list(dict.fromkeys(root.CI_METRICS+'brier_open brier_new brier_three pre_at_event exec_at_event fallback_fraction activation22 change22'.split()))
    root.CI_GROUPS=list(dict.fromkeys(root.CI_GROUPS+'exit_open exit_new exit_early exit_both open10 new10'.split()))
    root.report(base,planned)
