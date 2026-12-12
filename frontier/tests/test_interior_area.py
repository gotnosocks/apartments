import pytest

from rentfrontier.interior_area import interior_area


@pytest.mark.parametrize(
    "txt,expected",
    [
        ("This sunny 1,250 sq. ft. duplex has three bedrooms.", 1250),
        ("Apartment is approximately 830 square feet.", 830),
        ("735 sq.ft. apartment near transit.", 735),
        ("800sf of living space", 800),
        ("1,320 sqft 2 bedroom", 1320),
        ("The unit has 900 square feet of indoor space.", 900),
        ("The home is 800 sq ft plus a private terrace.", None),
        ("Apartments ranging from 650 to 1,250 sq ft.", None),
        ("Two apartments available. 850 SF studio.", None),
        ("This apartment has 700 sq ft of roof deck.", None),
        ("Apartment features 2500 square feet of amenities.", None),
        ("This unit has 500 SF plus 200 SF of private space.", None),
        ("Over 1,500 sqft apartment.", None),
        ("An apartment is 2,500 square feet.", None),
        ("Apartment $900 sqft", None),
        ("The apartment is $ 900 sqft.", None),
        ("Apartment is 1,200.5 sqft.", None),
        ("Free gym, 1,100 sf", None),
        ("Room for rent in a 1,000 sq ft apartment", None),
        ("At least 800 square feet of living space", None),
        ("1,000 sqft apartment and 400 SF basement.", None),
        ("An 850 sq ft roof deck, and a gym.", None),
        ("Unit: 850 SF of shared space.", None),
        (None, None),
    ],
)
def test_area(txt, expected):
    assert interior_area(txt, 1) == expected
