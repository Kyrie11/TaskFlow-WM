"""Model names, no CUDA or PyTorch import in the scheduler."""
MODES=('global','relative','map_raw','resource','raw','exposure','hybrid')
LEGACY_MODES=MODES
V11_MODES=tuple('v11_'+m for m in LEGACY_MODES)
V2A_MODES=('v2a_persistent','v2a_refresh')
V12_MODES=('v12_exposure_pair','v12_exposure_temporal','v12_hybrid_temporal')
V2B_MODES=('v2b_feature_refresh','v2b_feature_persistent','v2b_bind_only','v2b_anchor_only')
V13_MODES=('v13_velocity_init','v13_ego_only','v13_no_self','v13_mask','v13_generic','v13_typed','v13_both','v13_residual')
V2C_MODES=('v2c_feature_bind_only','v2c_feature_anchor_only')
MODES=LEGACY_MODES+V11_MODES+V2A_MODES+V12_MODES+V2B_MODES+V13_MODES+V2C_MODES
