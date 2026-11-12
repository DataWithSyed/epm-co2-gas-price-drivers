from drivers.carbon import carbon_intensity_t_per_mwh_e, m0_carbon_adjusted


def test_surplus_and_mustrun_have_zero_intensity():
    assert carbon_intensity_t_per_mwh_e("surplus") == 0.0
    assert carbon_intensity_t_per_mwh_e("lignite_mustrun") == 0.0


def test_ccgt_adjustment_sign_and_magnitude():
    # IPCC gas 0.202 t/MWh_th / mid-eta 0.53 ≈ 0.381 t/MWh_e; * 6.5 €/t ≈ 2.48 €/MWh
    out = m0_carbon_adjusted([100.0], ["gas_ccgt"], [76.02], [82.52])
    assert 2.0 < float(out[0] - 100.0) < 3.0


def test_higher_eua_raises_coal_more_than_gas():
    gas = float(m0_carbon_adjusted([0], ["gas_ccgt"], [0], [10])[0])
    coal = float(m0_carbon_adjusted([0], ["hard_coal"], [0], [10])[0])
    assert coal > gas
