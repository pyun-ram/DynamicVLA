PROJECT_ROOT=$(pwd)
NUM_EPISODES=${1:-1000}
DATASET_NAME=${2:-20260604_dynamicvla_data}
cd ${PROJECT_ROOT}
mkdir ${DATASET_NAME}
conda activate isaaclab
python simulations/simulate.py \
    --headless --enable_cameras --save \
    --task pick --robot franka \
    -n ${NUM_EPISODES} --seed 42 \
    --scene_dir ${PROJECT_ROOT}/scenes \
    --object_dir ${PROJECT_ROOT}/objects \
    -o ${PROJECT_ROOT}/${DATASET_NAME}/

python simulations/simulate.py \
    --headless --enable_cameras --save \
    --task place --robot franka \
    -n ${NUM_EPISODES} --seed 42 \
    --scene_dir ${PROJECT_ROOT}/scenes \
    --object_dir ${PROJECT_ROOT}/objects \
    -o ${PROJECT_ROOT}/${DATASET_NAME}/

python simulations/simulate.py \
    --headless --enable_cameras --save \
    --task long-horizon --robot franka \
    -n ${NUM_EPISODES} --seed 42 \
    --scene_dir ${PROJECT_ROOT}/scenes \
    --object_dir ${PROJECT_ROOT}/objects \
    -o ${PROJECT_ROOT}/${DATASET_NAME}/