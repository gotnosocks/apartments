import pytest

from rentfrontier.net_months import masked, net_months


@pytest.mark.parametrize(
    "description,expected",
    [
        ("Net effective rent reflects 1 month free on a 12 month lease.", 1.0),
        ("2 months free on a 24 month lease. Net rent shown.", 2.0),
        ("Net effective rent based on 1.5 months free", 1.5),
        ("NER includes six weeks free", 1.5),
        ("One month free. Net-effective pricing.", 1.0),
        ("First and last month free! Net effective.", 2.0),
        ("8 weeks free, net price shown.", 2.0),
    ],
)
def test_claims(description, expected):
    assert net_months(description) == expected


@pytest.mark.parametrize(
    "text",
    [
        None,
        "",
        "No broker fee",
        "Net effective price only",
        "One month free",
        "Gross price is advertised, net rent includes one month free",
        "Net effective rent based on 1 month free on a 10 month lease",
        "Net effective rent with up to one month free",
        "Net rent based on 2 months free on select apartments",
        "One month free gym membership. Net rent advertised.",
        "One month free parking. Net rent advertised.",
        "Price not net effective. 1 month free",
        "Net price reflects 1 month free if you sign by Monday",
        "Net effective rent with 2 months free for qualified applicants",
        "Net price, one month free, no longer available",
        "Net rent based on one month free or two months free on a 24 month lease",
        "Net-effective pricing reflects 5 months free",
        "One week free, net rent shown",
        "Net effective rent, 2 months free not included in listed price",
        "Net rent has one month free. Unit 3K is excluded from all promotions.",
    ],
)
def test_abstain(text):
    assert net_months(text) is None


def test_numbers_are_hidden_before_parsing():
    template = "Net effective rent of {} based on one month free on a 13 month lease. Gross rent {}."
    claims = [
        template.format(a, b)
        for a, b in [
            ("$2,400.50", "$2600"),
            ("USD 12000", "USD 13000"),
            ("4800", "5,200"),
            ("3.6k", "3.9k"),
        ]
    ]
    assert len({masked(s) for s in claims}) == 1
    assert {net_months(s) for s in claims} == {1}


@pytest.mark.parametrize(
    "term,expected",
    [
        (" on a 12-month lease", 1),
        (" for a one-year lease", 1),
        (" on a 13 month lease", None),
        ("", None),
        (" on a two year lease", None),
    ],
)
def test_explicit_annual_term_required(term, expected):
    assert (
        net_months(
            "Net effective rent reflects one month free" + term, annual_only=True
        )
        == expected
    )
