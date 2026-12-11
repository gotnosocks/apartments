import pytest

from rentfrontier.fractional_beds import stated_half


@pytest.mark.parametrize(
    "text,beds",
    [
        ("This beautiful 1.5 BR apartment has extra space.", 2),
        ("A 2.5-bedroom with 1.5 bathrooms", 3),
        ("Large 3.5br/1bath railroad apartment", 4),
        ("1 1/2 bedrooms with an office", 2),
        ("Spacious 1½BD in a brownstone", 2),
        ("1.5 bedrooms. New 1.5-bedroom apartment.", 2),
        ("Spacious 1&frac12; bedroom", 2),
    ],
)
def test_advertised_half(text, beds):
    assert stated_half(text, beds) == beds - 0.5


@pytest.mark.parametrize(
    "text",
    [
        "2 bedroom 1.5 bath",
        "1.5 baths, bedrooms: 2",
        "2.5 beds",
        "1.5 bed and 2 bedroom units",
        "1 or 1.5 bedroom",
        "1.5 bedrooms and a studio",
        "Not 1.5 bedrooms",
        "1.5 and 2.5 bedrooms",
        "1.5 bedrooms. Multiple units available.",
        "Spacious 1.5 bedroom. Flex 2",
        "A 1.5 bedroom or two-bedroom",
        "Bath: 1.5 Bed: 2",
        "11.5 bedroom",
        "$1.5 BR",
        "Unit #1.5 BR",
        "Private room for rent in a 1.5 bed",
        None,
    ],
)
def test_abstain(text):
    assert stated_half(text, 2) is None
