/* Export runtime world landmarks to stdout and retain the authored BVH. */
#include "sprongmotion.h"
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    if (argc != 5) {
        fprintf(stderr, "Usage: sprong_export model.gguf prompt seed output.bvh\n");
        return 2;
    }
    sm_model model = sm_load_model(argv[1]);
    if (!sm_is_model_valid(model)) {
        fprintf(stderr, "%s\n", sm_get_error());
        return 1;
    }
    sm_motion motion = sm_generate_motion(model, argv[2], 10.0f, atoi(argv[3]));
    if (!sm_is_motion_valid(motion) || !sm_export_motion_bvh(motion, argv[4])) {
        fprintf(stderr, "%s\n", sm_get_error());
        return 1;
    }
    for (int i = 0; i < model.joint_count; ++i)
        fprintf(stderr, "%s\n", model.joint_names[i]);
    size_t count = (size_t)motion.frame_count * (size_t)model.joint_count * 3;
    int failed = fwrite(motion.joints, sizeof(float), count, stdout) != count || fflush(stdout) != 0;
    sm_unload_motion(motion);
    sm_unload_model(model);
    return failed;
}
