from tf20 import report as rpt
def report(*args,**kwargs):
    rpt.PAIRS="""base-off direct-off
base-nom direct-off
base-rest direct-off
base-off base-nom
base-off base-rest
base-nom base-rest
refresh-maint base-off
refresh-maint refresh-range
refresh-maint refresh-off
hold-maint refresh-maint
bridge-maint refresh-maint
bridge-maint hold-maint
forced-maint refresh-maint
dual-maint refresh-maint
dual-maint base-off
dual-maint forced-maint
dual-maint bridge-maint
dual-maint dual-maint@forced-maint
bridge-maint bridge-maint@refresh-maint"""
    rpt.CI_METRICS=rpt.CI_METRICS+'brier_open brier_new brier_three'.split()
    rpt.CI_GROUPS=rpt.CI_GROUPS+'exit_open exit_new exit_early exit_both'.split()
    return rpt.report(*args,**kwargs)
