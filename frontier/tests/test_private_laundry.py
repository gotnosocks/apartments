import pytest

from rentfrontier.private_laundry import placement


@pytest.mark.parametrize(
    "snippet",
    [
        "W/D in unit",
        "In-home Bosch washer/dryer",
        "Laundry in this apartment",
        "in unit stacked W & D",
        "washer and dryer located in the home",
        "In-unit\n   premium Bosch washer & dryer!",
        "laundry in each residence",
    ],
)
def test_explicit_placement(snippet):
    assert placement(snippet) == " ".join(snippet.lower().split()).strip("!")


@pytest.mark.parametrize(
    "snippet",
    [
        None,
        "",
        "Private laundry",
        "private patio and laundry",
        "washer/dryer",
        "dishwasher & dryer in unit",
        "Plumbing ready for W/D in the unit.",
        "Option to add laundry in the unit for an additional monthly payment.",
        "AC in unit laundry in building",
        "control in unit W/D in bldg",
        "In unit W/D avail",
        "In-home laundry in most residences",
        "Laundry in unit available upon request",
        "Washer / Dryer in Unit - hookups only",
        "No W/D in unit",
        "doesn’t have laundry in the apartment",
        "Non-working in-unit laundry",
        "washer/dryer in apartment building",
        "W/D in unit. Some units may differ.",
        "Not every apartment has in-unit laundry",
        "In-unit laundry not included",
        "In-unit laundry service",
        "In-unit laundry. It costs an additional $50.",
        "Shared washer/dryer in the apartment",
        "in-unit laundry connections",
        "W/D in unit is available",
        "W/D in unit for a fee",
        "In-unit laundry coming soon",
        "In-unit laundry can be added",
        "Space for a W/D in unit",
    ],
)
def test_insufficient_or_conditional(snippet):
    assert placement(snippet) is None


@pytest.mark.parametrize(
    "text",
    [
        "WASHER/DRYER IN THE APT. (Extra $75/Month)",
        "WASHER/DRYER IN THE APT. (Extra [masked]/Month)",
        "Ask how you can get laundry in your unit",
        "Inquire about W/D in the apartment.",
        "Washer and dryer in unit ($50/mo).",
    ],
)
def test_machine_offer_needing_a_separate_arrangement(text):
    assert placement(text) is None
