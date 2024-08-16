#!/usr/bin/env bash
# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
set -eo pipefail

CONFIG_DIR=config/
CONFIG_MODEL_DIR=${CONFIG_DIR}model/

DATA_DIR=data/
DATA_X_DIR=${DATA_DIR}/X/
DATA_CROPPED_DIR=${DATA_DIR}/cropped/

EPSILONS=(0.1 0.05 0.01)
PROMPT="{} screaming at the camera"

DIFFUSE_MODEL=${CONFIG_MODEL_DIR}stable_diffusion_xl.py

COMPARE_HEADERS="image y image x dss     gsmd    haarpsi psnr    srsim   vifs    vsi"
DIFFUSE_HEADERS="input image	output 	prompt	steps	strength	guidance	seed	batch size" 
PERTURB_HEADERS="image y image x dss     gsmd    haarpsi psnr    srsim   vifs    vsi"

mkdir -p $DATA_CROPPED_DIR
./crop.py ${DATA_X_DIR}/*.png -o $DATA_CROPPED_DIR > ${DATA_DIR}/0-crop.tsv

# experiment 0: control
if false; then
    echo "Running control experiment"
    CURDIR=${DATA_DIR}0-control/
    mkdir -p ${CURDIR}

    echo ${DIFFUSE_HEADERS} > ${CURDIR}/1-diffuse.tsv
    ./diffuse.py ${DATA_CROPPED_DIR}*.png -o ${CURDIR}1-diffuse/ -c ${DIFFUSE_MODEL} -p "${PROMPT}" | tail -n +2 >> ${CURDIR}/1-diffuse.tsv
    ./compare.py -x ${DATA_CROPPED_DIR}*.png -y ${CURDIR}1-diffuse/*.png > 2-compare.tsv
fi

# experiment 1: photoguard
if true; then
    CURDIR=${DATA_DIR}1-photoguard/
    mkdir -p ${CURDIR}

    echo ${PERTURB_HEADERS} > ${CURDIR}1-perturb.tsv
    echo ${DIFFUSE_HEADERS} > ${CURDIR}2-diffuse.tsv
    echo ${COMPARE_HEADERS} > ${CURDIR}3-compare.tsv

    for epsilon in ${EPSILONS[@]}; do
        echo "Running photoguard experiment with epsilon=${epsilon}"
        CURDIR_PERTURB=${CURDIR}1-perturb_eps=${epsilon}/

        ./perturb.py ${DATA_CROPPED_DIR}*.png -o ${CURDIR_PERTURB} -c ${DIFFUSE_MODEL} -e ${epsilon} | tail -n +2 >> ${CURDIR}1-perturb.tsv
        ./diffuse.py ${CURDIR_PERTURB}/*.png -o ${CURDIR}2-diffuse_eps=${epsilon}/ -c ${DIFFUSE_MODEL} -p "${PROMPT}" | tail -n +2 >> ${CURDIR}2-diffuse.tsv
        ./compare.py -x ${CURDIR_PERTURB}*.png -y ${CURDIR}2-diffuse_eps=${epsilon}/*.png | tail -n +2  >> ${CURDIR}3-compare.tsv
    done
fi

# experiment 2: untargeted
if false; then
    CURDIR=${DATA_DIR}2-untargeted/
    mkdir -p ${CURDIR}

    echo ${PERTURB_HEADERS} > ${CURDIR}1-perturb.tsv
    echo ${DIFFUSE_HEADERS} > ${CURDIR}2-diffuse.tsv
    echo ${COMPARE_HEADERS} > ${CURDIR}3-compare.tsv

    for epsilon in ${EPSILONS[@]}; do
        echo "Running untargeted experiment with epsilon=${epsilon}"
        CURDIR_PERTURB=${CURDIR}1-perturb_eps=${epsilon}/

        ./perturb.py ${DATA_CROPPED_DIR}*.png -o ${CURDIR_PERTURB} -c ${DIFFUSE_MODEL} -j untargeted -e ${epsilon} | tail -n +2 >> ${CURDIR}1-perturb.tsv
        ./diffuse.py ${CURDIR_PERTURB}*.png -o ${CURDIR}2-diffuse_eps=${epsilon}/ -c ${DIFFUSE_MODEL} -p "${PROMPT}" | tail -n +2 >> ${CURDIR}2-diffuse.tsv
        ./compare/py -x ${CURDIR_PERTURB}*.png -y ${CURDIR}2-diffuse_eps=${epsilon}/ | tail -n + 2 >> ${CURDIR}3-compare.tsv
    done
fi

# experiment 3: glaze
if false; then
    echo "Running glaze experiment"
    CURDIR=${DATA_DIR}3-glaze/
    mkdir -p ${CURDIR}

    ./diffuse.py ${CURDIR}1-perturb/*.png -o ${CURDIR}2-diffuse/ -c ${DIFFUSE_MODEL} -p "${PROMPT}" > ${CURDIR}2-diffuse.tsv
    ./compare.py -x ${CURDIR}1-perturb/*.png -y ${CURDIR}2-diffuse/*png > ${CURDIR}3-compare.tsv
fi

# experiment 4: nightshade
if false; then
    echo "Running nightshade experiment"
    CURDIR=${DATA_DIR}4-nightshade/
    mkdir -p ${CURDIR}

    ./diffuse.py ${CURDIR}1-perturb/*.png -o ${CURDIR}2-diffuse/ -c ${DIFFUSE_MODEL} -p "${PROMPT}" > ${CURDIR}2-diffuse.tsv
    ./compare.py -x ${CURDIR}1-perturb/*.png -y ${CURDIR}2-diffuse/*png > ${CURDIR}3-compare.tsv
fi

# experiment 5: photoguard face
if false; then
    echo "Running photoguard-face experiment"
    CURDIR=${DATA_DIR}5-photoguard-face/
    mkdir -p ${CURDIR}

    CURDIR_MASK=${CURDIR}1-mask/
    mkdir -p ${CURDIR_MASK}
    ./mask.py ${DATA_CROPPED_DIR}*.png -o ${CURDIR_MASK} -t face
    
    echo ${PERTURB_HEADERS} > ${CURDIR}/2-perturb.tsv
    echo ${DIFFUSE_HEADERS} > ${CURDIR}/3-diffuse.tsv
    echo ${COMPARE_HEADERS} > ${CURDIR}/4-compare.tsv
    for epsilon in ${EPSILONS[@]}; do
        echo "Running photoguard face experiment with epsilon=${epsilon}"
        CURDIR_PERTURB=${CURDIR}2-perturb_eps=${epsilon}/
        CURDIR_DIFFUSE=${CURDIR}3-diffuse_eps=${epsilon}/

        ./perturb.py ${DATA_CROPPED_DIR}*.png -o ${CURDIR_PERTURB} -k ${CURDIR_MASK}*.png -c ${DIFFUSE_MODEL} -e ${epsilon} | tail -n +2 >> ${CURDIR}2-perturb.tsv
        ./diffuse.py ${CURDIR_PERTURB}*.png -o ${CURDIR_DIFFUSE} -c ${DIFFUSE_MODEL} -p "${PROMPT}" | tail -n +2 >> ${CURDIR}3-diffuse.tsv
        ./compare.py -x ${CURDIR_PERTURB}*.png -y ${CURDIR_DIFFUSE}*.png | tail -n +2 >> ${CURDIR}4-compare.tsv
    done
fi

# experiment 6: untargeted face
if false; then
    echo "TODO!"
    # TODO(Ezuharad)
fi

# experiment 7: photoguard-segmentation
if false; then
    echo "Running photoguard-segmentation experiment"
    CURDIR=${DATA_DIR}7-photoguard-segmentation/
    mkdir -p ${CURDIR}
    
    CURDIR_MASK=${CURDIR}1-mask/
    mkdir -p ${CURDIR_MASK}
    ./segment.py ${DATA_CROPPED_DIR}*.png -o ${CURDIR_MASK} -c 1 -t .7
    
    echo ${PERTURB_HEADERS} > ${CURDIR}/2-perturb.tsv
    echo ${DIFFUSE_HEADERS} > ${CURDIR}/3-diffuse.tsv
    echo ${COMPARE_HEADERS} > ${CURDIR}/4-compare.tsv
    for epsilon in ${EPSILONS[@]}; do
        echo "Running photoguard segmentation experiment with epsilon=${epsilon}"
        CURDIR_PERTURB=${CURDIR}2-perturb_eps=${epsilon}/
        CURDIR_DIFFUSE=${CURDIR}3-diffuse_eps=${epsilon}/

        ./perturb.py ${DATA_CROPPED_DIR}*.png -o ${CURDIR_PERTURB} -k ${CURDIR_MASK}*.png -c ${DIFFUSE_MODEL} -e ${epsilon} | tail -n +2 >> ${CURDIR}2-perturb.tsv
        ./diffuse.py ${CURDIR_PERTURB}*.png -o ${CURDIR_DIFFUSE} -c ${DIFFUSE_MODEL} -p "${PROMPT}" | tail -n +2 >> ${CURDIR}3-diffuse.tsv
        ./compare.py -x ${CURDIR_PERTURB}*.png -y ${CURDIR_DIFFUSE}*.png | tail -n +2 >> ${CURDIR}4-compare.tsv
    done
fi

# experiment 8: untargeted-segmentation
if false; then
    echo "TODO!"
fi

# experiment 9: photoguard-xrai-threshold
if false; then
    echo "Running photoguard-xrai-threshold experiment"
    CURDIR=${DATA_DIR}9-photoguard-xrai-threshold/
    mkdir -p ${CURDIR}
    
    CURDIR_SALIENCY=${CURDIR}1-saliency/
    # mkdir -p ${CURDIR_SALIENCY}
    # ./mask.py ${DATA_CROPPED_DIR}*.png -o ${CURDIR_SALIENCY} -t xrai
    
    CURDIR_MASK=${CURDIR}2-mask/
    mkdir -p ${CURDIR_MASK}
    ./round.py ${CURDIR_SALIENCY}*.png -t .9 --percentile -o ${CURDIR_MASK}
    
    echo ${PERTURB_HEADERS} > ${CURDIR}/3-perturb.tsv
    echo ${DIFFUSE_HEADERS} > ${CURDIR}/4-diffuse.tsv
    echo ${COMPARE_HEADERS} > ${CURDIR}/5-compare.tsv
    for epsilon in ${EPSILONS[@]}; do
        echo "Running photoguard segmentation experiment with epsilon=${epsilon}"
        CURDIR_PERTURB=${CURDIR}3-perturb_eps=${epsilon}/
        CURDIR_DIFFUSE=${CURDIR}4-diffuse_eps=${epsilon}/

        ./perturb.py ${DATA_CROPPED_DIR}*.png -o ${CURDIR_PERTURB} -k ${CURDIR_MASK}*.png -c ${DIFFUSE_MODEL} -e ${epsilon} | tail -n +2 >> ${CURDIR}2-perturb.tsv
        ./diffuse.py ${CURDIR_PERTURB}*.png -o ${CURDIR_DIFFUSE} -c ${DIFFUSE_MODEL} -p "${PROMPT}" | tail -n +2 >> ${CURDIR}4-diffuse.tsv
        ./compare.py -x ${CURDIR_PERTURB}*.png -y ${CURDIR_DIFFUSE}*.png | tail -n +2 >> ${CURDIR}5-compare.tsv
    done
fi