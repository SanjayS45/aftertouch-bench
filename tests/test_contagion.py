from aftertouch.contagion import spread


def test_direct_contact():
    assert spread([("item0", "pad0"), ("item1", "pad1")], "pad0") == {"pad0", "item0"}


def test_indirect_contact_goes_through_a_clean_pad():
    log = [("item0", "pad0"), ("item0", "pad1"), ("item1", "pad1")]
    assert spread(log, "pad0") == {"pad0", "item0", "pad1", "item1"}


def test_order_matters():
    log = [("item1", "pad1"), ("item0", "pad0"), ("item0", "pad1")]
    assert spread(log, "pad0") == {"pad0", "item0", "pad1"}


def test_untouched_source_contaminates_nothing():
    assert spread([("item0", "pad1")], "pad0") == {"pad0"}


def test_items_contaminate_each_other():
    assert "item1" in spread([("item0", "pad0"), ("item0", "item1")], "pad0")
