import pytest
import av.usbaudio as mod

CASES = [
    ("usb_feedback_fixed_filter", (1,)),
    ("usb_urb_generation_cancel", (1,)),
    ("usb_duplex_clock_master", (1,)),
    ("usb_underrun_timestamp", (1,)),
    ("usb_resampler_state_clear", (1,)),
    ("usb_hotplug_enum_rebuild", (1,)),
    ("usb_rate_switch_glitch", (1,)),
    ("load_usbaudio", (1,)),
    ("open_usbaudio", (1,)),
    ("present_usbaudio", (1,)),
    ("validate_usbaudio", (1,)),
    ("metrics_usbaudio", (1,)),
    ("audit_usbaudio", (1,)),
    ("fallback_usbaudio", (1,)),
    ("determinism_usbaudio", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
