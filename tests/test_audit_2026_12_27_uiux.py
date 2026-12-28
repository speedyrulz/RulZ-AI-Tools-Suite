"""UI audit of 27 December 2026: the look dialog with the keyboard, the theme button's name and the line over a
recommendation made without a scan (findings 5, 6 and 9)."""

from nicegui import ui

from rulz_optimizer.ui import theme
from test_audit_2026_12_ui import env, recommend_ready, settle  # noqa: F401


def test_5_the_look_can_be_chosen_with_the_keyboard(env):  # noqa: F811
    async def scenario(h):
        with h.user.client:
            theme.choose_look(theme.PageLook())
        cards = h.els(ui.column, lambda c: "rz-look" in c.classes)[-2:]
        assert [(c.props["role"], str(c.props["tabindex"]), c.props["aria-checked"]) for c in cards] == [
            ("radio", "0", "true"), ("radio", "0", "false")]
        for card, key in ((cards[1], "keydown.enter"), (cards[0], "keydown.space.prevent")):
            handler = next(x for x in card._event_listeners.values() if x.type == key).handler
            with card:
                handler(None)
            assert [c.props["aria-checked"] for c in cards] == ["true" if c is card else "false" for c in cards]
    env(scenario)


def test_6_the_theme_button_has_a_name(env):  # noqa: F811
    async def scenario(h):
        icon = h.els(ui.icon, lambda e: e.props.get("name") == "light_mode" and "rz-dark-only" in e.classes)[0]
        assert icon.parent_slot.parent.props.get("aria-label") == "Switch between the dark and the light look"
    env(scenario)


def test_9_a_recommendation_without_a_scan_says_so(env):  # noqa: F811
    async def scenario(h):
        await recommend_ready(h)
        h.state.scan = None
        model = h.field("Model", ui.select, "recommend")
        model.set_value(next(k for k in model.options if k != model.value))
        await settle(0.2)
        h.click(h.button("Recommend settings", "recommend"))
        await settle(0.5)
        line = f"{h.state.rec.steps} steps. No dataset scanned: uses defaults for the dataset size."
        assert line in h.labels("recommend") and "? images" not in " ".join(h.labels("recommend"))
    env(scenario)
