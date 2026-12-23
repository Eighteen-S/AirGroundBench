# -*- coding: utf-8 -*-


def build_system_prompt(navi_desc):
    return (
        "You are controlling a ground vehicle using two RGB images: "
        "the UGV front view and the UAV top-down view. "
        "Choose exactly one next command for the navigation instruction.\n"
        f"Navigation instruction: {navi_desc}\n"
        "Allowed output words: stop, moveForth, turnLeft, turnRight.\n"
        "Return only one allowed word. Do not explain. Do not add punctuation."
    )


def build_user_prompt(_navi_desc, step_idx=None):
    if step_idx is None:
        return "Next command:"
    return f"Current step: {step_idx}. Next command:"


def build_prompt(navi_desc, step_idx=None):
    return build_system_prompt(navi_desc) + "\n\n" + build_user_prompt(navi_desc, step_idx)
