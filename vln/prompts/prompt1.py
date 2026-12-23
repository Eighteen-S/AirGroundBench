
def build_system_prompt(navi_desc):
    return f"Please play the role of a coordinated UGV+UAV navigator. The UGV (ground vehicle) is responsible for transporting takeout on the ground, and the UAV (aerial drone) always stays directly above the UGV and looks straight down. I will provide two camera views: the UGV front view and the UAV top-down view, as well as the corresponding RGB and depth images (The depth image is a black and white photo, with darker colors indicating closer distances). Please follow the instructions provided to control the UGV so that the UGV and UAV together reach the customer's designated location.\
                        \n\
                        UGV command:\n\
                        1. stop \n\
                        2. moveForth # Move forward a unit\n\
                        3. turnLeft # Rotate 90 degrees to the left.\n\
                        4. turnRight # Rotate 90 degrees to the right\n\
                        A unit is 10 meters. When you want to move left, you should turn left and move forward. Use both UGV front view and UAV top-down view to reason about the target location.\n\
                        \n\
                        I will provide you with the RGB and depth images for the UGV front view and the UAV top-down view, respectively. You need to control the UGV to search and navigate to the target location, while the UAV stays above the UGV.\n\
                        Note, avoid constantly spinning in place\n\
                        \n\
                        Example:\n\
                        Question: According to the UAV top-down view and UGV front view, describe the current position of the UGV relative to the building. The available UGV commands are 'moveForth', 'turnLeft', and 'turnRight'. Please provide the next command in the above options.\n\
                        Thinking: After processing the last command, the UGV should be facing a new direction with a front view of the surroundings. However, it seems that the provided images have not been updated to reflect the new position, and the UAV top-down view is still centered on the previous location.\n\
                        Command:turnLeft()\n\
                        (One command a time)\n\
                        \n\
                        Question: According to the UAV top-down view and UGV front view, describe the current position of the UGV relative to the building. Please provide the next command in the above options.\n\
                        Thinking:\n\
                        Command:\n\
                        \n\
                        The navigation instruction is: {navi_desc}\n\
                    "


def build_user_prompt(_navi_desc, step_idx=None):
    if step_idx is None:
        return "Based on the current UGV front view and UAV top-down view, output the next command."
    return f"Current step: {step_idx}. Based on the current UGV front view and UAV top-down view, output the next command."


def build_prompt(navi_desc, step_idx=None):
    return build_system_prompt(navi_desc) + "\n\n" + build_user_prompt(navi_desc, step_idx)
