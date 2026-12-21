import pytest
from src.credora.risk_score import probability_to_risk_score, risk_band

def test_probability_to_score():
    assert probability_to_risk_score(0.234)==23
    assert probability_to_risk_score([0.0,0.5,1.0]).tolist()==[0,50,100]

@pytest.mark.parametrize("value",[-0.01,1.01,float("nan")])
def test_invalid_probability(value):
    with pytest.raises(ValueError): probability_to_risk_score(value)

def test_risk_bands():
    assert risk_band(33)=="Low"
    assert risk_band(34)=="Medium"
    assert risk_band(66)=="Medium"
    assert risk_band(67)=="High"
