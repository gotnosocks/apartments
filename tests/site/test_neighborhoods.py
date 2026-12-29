"""The Neighborhoods page and the file of StreetEasy boundaries it draws."""

import re

import pytest

from apartments.site import neighborhoods
from apartments.site.web import create_app


@pytest.fixture
def page(tmp_path):
    return create_app(tmp_path).test_client().get("/neighborhoods")


def test_the_page_needs_no_published_data(page):
    assert page.status_code == 200
    assert "<h1>Neighborhoods</h1>" in page.get_data(as_text=True)


def test_the_page_may_load_tiles_and_keeps_scripts_and_data_local(page):
    policy = page.headers["Content-Security-Policy"]
    assert "img-src 'self' data: https://server.arcgisonline.com;" in policy
    assert "script-src 'self';" in policy and "connect-src 'self';" in policy
    html = page.get_data(as_text=True)
    assert " style=" not in html and "<style" not in html


def test_the_page_lists_every_area_and_serves_its_file(tmp_path):
    client = create_app(tmp_path).test_client()
    html = client.get("/neighborhoods").get_data(as_text=True)
    ids = [int(i) for i in re.findall(r'<li><a href="#(\d+)">', html)]
    areas = neighborhoods.load()["areas"]
    assert sorted(ids) == sorted(a["id"] for a in areas)
    served = client.get(re.search(r'data-areas="([^"]+)"', html).group(1))
    assert served.status_code == 200
    assert served.get_json() == neighborhoods.load()


def test_an_area_inside_another_is_drawn_after_it():
    seen = set()
    for area in neighborhoods.load()["areas"]:
        assert area["inside"] is None or area["inside"] in seen, area["name"]
        seen.add(area["id"])


def test_the_file_holds_neighborhoods_and_no_groupings():
    # Staten Island has a Chelsea too, so names are looked up with their borough.
    listed = neighborhoods.load()["areas"]
    chelsea = {a["id"]: a["borough"] for a in listed if a["name"] == "Chelsea"}
    assert chelsea[115] == "Manhattan" and len(chelsea) == 2
    areas = {a["name"]: a for a in listed}
    assert areas["West Chelsea"]["inside"] == 115
    assert {"Midtown East", "Hoboken", "Williamsburg"} <= set(areas)
    assert not {"Manhattan", "NYC and NJ"} & set(areas)
    assert not [n for n in areas if n.startswith("All ")]
