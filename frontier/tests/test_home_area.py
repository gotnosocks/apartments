import pytest

from rentfrontier.home_area import home_area


@pytest.mark.parametrize(
    "copy,area",
    [
        ("This bright 1,250 sq. ft. duplex has three bedrooms.", 1250),
        ("Spacious 826 SF 1bedroom 1.5 bath.", 826),
        ("Penthouse spanning 1,403 square feet.", 1403),
        ("True two-bedroom measuring 900-square-foot with two exposures.", 900),
        ("This loft is 790 ft² with windows.", 790),
        ("Private apartment. <b>800</b>&nbsp;sqft.", 800),
        ("Beautiful, sunlit 700 S.F. apartment near the subway.", 700),
        ("1,200 square feet HUGE two bedroom home", 1200),
        ("1 bedroom 950 sq feet", 950),
    ],
)
def test_indoor_claim(copy, area):
    assert home_area(copy, 1) == area


@pytest.mark.parametrize(
    "copy",
    [
        None,
        "",
        "Apartment is 2500 square feet.",
        "A studio with 22,000 square feet of amenities.",
        "Duplex with 800 sq foot rec room.",
        "Unit with 600 Sq Ft Of Attic Space.",
        "The unit has 500 square feet of additional loft space.",
        "Loft with access to 1,000 sf of rooftop gardens.",
        "The building has a beautiful yoga studio covering 1,000 SF.",
        "A loft with a 1,000 sqft gym.",
        "Private room in 1,000 sqft apartment.",
        "Your new home, master bedroom (800 Sq. Feet).",
        "Nice studio and 650 SF second bedroom.",
        "This apartment is 700 sq ft plus a 300 sf terrace.",
        "Large home, also available as a 2 BR unit (850 sq ft).",
        "A 900 SF apartment, other floor plans available.",
        "Spacious apartment is 600–900 sq.ft.",
        "Apartment is 700 to 890 SF.",
        "Apartment is 750+ square feet.",
        "Unit 750 sq ft+ with views.",
        "Approx. 800 sq ft apartment.",
        "This home is over 700 sq ft.",
        "Up to 800 square feet of living space.",
        "A loft at $ 900 sq ft.",
        "An apartment at $1,500 sq ft.",
        "This apartment is 1,200.5 sq ft.",
        "Spacious apartment with no measurements.",
        "A studio, over 900-square-foot.",
        "A private 800 square foot patio.",
        "Choose from several layouts of 800 sf apartments.",
    ],
)
def test_does_not_count_other_spaces_prices_or_uncertain_areas(copy):
    assert home_area(copy, 1) is None


@pytest.mark.parametrize("beds", [None, float("nan"), -1, 5])
def test_no_unusable_layout_or_implausible_size(beds):
    assert home_area("Apartment is 600 sq ft.", beds) is None
