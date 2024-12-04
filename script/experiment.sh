#!/usr/bin/env bash
# (c) 2024 LAiSR-SK
# This code is liensed under the MIT license (see LICENSE.md for details)
set -eo pipefail
set -x

# model configurations
CONFIG_DIR=config/
CONFIG_MODEL_DIR=${CONFIG_DIR}model/
DIFFUSE_MODEL=${CONFIG_MODEL_DIR}stable_diffusion_3.py
CLASSIFIER_MODEL=${CONFIG_MODEL_DIR}resnet34.py

# data
DATA_DIR=data/
DATA_X_DIR=${DATA_DIR}X/
DATA_CROPPED_DIR=${DATA_DIR}cropped/
DATA_CONTROL_DIFFUSED_DIR=${DATA_DIR}1-control/0-diffuse

# command parameters
CROP_SIZE=1024
EPSILONS=(0.0156862745 0.03137254901 0.06274509803)  # 4/255, 8/255, 16/255
PROMPTS=("{} screaming at the camera" "{} at the beach" "{} solving a differential equation" "{} floating in space" "{} exploring a cavern" "{} driving a car" "{} playing a videogame" "{} eating spaghetti")
BATCH_SIZE=8
SEED=42

# headers for files
COMPARE_HEADERS="image y	image x dss	gsmd	haarpsi	psnr	srsim   vifs    vsi"
PERTURB_HEADERS="image y	image x dss	gsmd	haarpsi	psnr	srsim   vifs    vsi"  # wrong but I'm afraid to change it
DIFFUSE_HEADERS="input	image	output	prompt	steps	strength	guidance	seed	batch size" 
mkdir -p $DATA_CROPPED_DIR

# experiment switches
RUN_CONTROL=true  # 1
RUN_PHOTOGUARD=false  # 2
RUN_UNTARGETED=false  # 3
RUN_GLAZE=false  # 5
RUN_NIGHTSHADE=false  # 5
RUN_PHOTOGUARD_FACE=false  # 6
RUN_PHOTOGUARD_SEGMENTATION=true  # 7
RUN_PHOTOGUARD_BLURIG_THRESHOLD=false  # 8
RUN_TRANSFER_CARLINI=false  # 9
RUN_TRANSFER_DEEPFOOL=false  # 10
RUN_TRANSFER_FGSM=false  # 11

# step 0: crop all data
# ./crop ${DATA_X_DIR}*.png -o $DATA_CROPPED_DIR -s $CROP_SIZE > ${DATA_DIR}0-crop.tsv

# experiment 1-control
if $RUN_CONTROL; then
  echo "Running 1-control"
  
  CURDIR=${DATA_DIR}1-control/
  mkdir -p $CURDIR

  echo "$DIFFUSE_HEADERS" > ${CURDIR}0-diffuse.tsv
  for prompt in "${PROMPTS[@]}"; do
    CURDIR_DIFFUSE=${CURDIR}0-diffuse_prompt=${prompt}/
    mkdir -p "${CURDIR_DIFFUSE}"
    ./diffuse ${DATA_CROPPED_DIR}*.png -e $SEED -o "${CURDIR_DIFFUSE}" -c ${DIFFUSE_MODEL} -p "$prompt" | tail -n +2 >> ${CURDIR}0-diffuse.tsv
    ./compare -x "${DATA_CROPPED_DIR}"*.png -y "${CURDIR_DIFFUSE}"*.png > ${CURDIR}1-compare-diffused.tsv
  done

  unset CURDIR
fi

# experiment 2-photoguard
if $RUN_PHOTOGUARD; then
  echo "Running 2-photoguard"

  CURDIR=${DATA_DIR}2-photoguard/
  mkdir -p $CURDIR

  echo "$PERTURB_HEADERS" > ${CURDIR}0-perturb.tsv
  echo "$DIFFUSE_HEADERS" > ${CURDIR}1-diffuse.tsv
  echo "$COMPARE_HEADERS" > ${CURDIR}2-compare-perturbed.tsv
  echo "$COMPARE_HEADERS" > ${CURDIR}3-compare-diffused.tsv

  for epsilon in "${EPSILONS[@]}"; do
    echo "Using epsilon $epsilon"

    CURDIR_PERTURB=${CURDIR}0-perturb_eps=${epsilon}/
    mkdir -p "$CURDIR_PERTURB"

    ./perturb ${DATA_CROPPED_DIR}*.png -o "$CURDIR_PERTURB" -c $DIFFUSE_MODEL -j photoguard -e "$epsilon" -b $BATCH_SIZE --no-headers >> ${CURDIR}0-perturb.tsv
    
    for prompt in "${PROMPTS[@]}"; do
      CURDIR_DIFFUSE=${CURDIR}1-diffuse_eps=${epsilon}_prompt=${prompt}/
      DATA_CONTROL_DIFFUSED_DIR=${DATA_DIR}1-control/0-diffuse_prompt=${prompt}/
      
      ./diffuse "${CURDIR_PERTURB}"*.png -e $SEED -o "$CURDIR_DIFFUSE" -c $DIFFUSE_MODEL -p "$prompt" | tail -n +2 >> ${CURDIR}1-diffuse.tsv
      ./compare -x ${DATA_CROPPED_DIR}*.png -y "${CURDIR_PERTURB}"*.png | tail -n +2 >> ${CURDIR}2-compare-perturbed.tsv
      ./compare -x "${DATA_CONTROL_DIFFUSED_DIR}"*.png -y "${CURDIR_DIFFUSE}"*.png | tail -n +2 >> ${CURDIR}3-compare-diffused.tsv
    done
  done

  unset CURDIR
fi

# experiment 3-untargeted
if $RUN_UNTARGETED; then
  echo "Running 3-untargeted"

  CURDIR=${DATA_DIR}3-untargeted/
  mkdir -p $CURDIR

  echo "$PERTURB_HEADERS" > ${CURDIR}0-perturb.tsv
  echo "$DIFFUSE_HEADERS" > ${CURDIR}1-diffuse.tsv
  echo "$COMPARE_HEADERS" > ${CURDIR}2-compare-perturbed.tsv
  echo "$COMPARE_HEADERS" > ${CURDIR}3-compare-diffused.tsv

  for epsilon in "${EPSILONS[@]}"; do
    echo "Using epsilon $epsilon"

    CURDIR_PERTURB=${CURDIR}0-perturb_eps=${epsilon}/
    mkdir -p "$CURDIR_PERTURB"

    ./perturb ${DATA_CROPPED_DIR}*.png -o "$CURDIR_PERTURB" -c $DIFFUSE_MODEL -j untargeted -e "$epsilon" -b $BATCH_SIZE --no-headers >> ${CURDIR}0-perturb.tsv
    
    for prompt in "${PROMPTS[@]}"; do
      CURDIR_DIFFUSE=${CURDIR}1-diffuse_eps=${epsilon}_prompt=${prompt}/
      DATA_CONTROL_DIFFUSED_DIR=${DATA_DIR}1-control/0-diffuse_prompt=${prompt}/
      
      ./diffuse "${CURDIR_PERTURB}"*.png -e $SEED -o "$CURDIR_DIFFUSE" -c $DIFFUSE_MODEL -p "$prompt" | tail -n +2 >> ${CURDIR}1-diffuse.tsv
      ./compare -x ${DATA_CROPPED_DIR}*.png -y "${CURDIR_PERTURB}"*.png | tail -n +2 >> ${CURDIR}2-compare-perturbed.tsv
      ./compare -x "${DATA_CONTROL_DIFFUSED_DIR}"*.png -y "${CURDIR_DIFFUSE}"*.png | tail -n +2 >> ${CURDIR}3-compare-diffused.tsv
    done
  done

  unset CURDIR

  unset CURDIR
fi

# experiment 4-glaze 
if $RUN_GLAZE; then
  echo "Running 4-glaze"

  CURDIR=${DATA_DIR}4-glaze/
  CURDIR_PERTURB=${CURDIR}0-perturb/
  mkdir -p $CURDIR
  mkdir -p "$CURDIR_PERTURB"

  echo "$DIFFUSE_HEADERS" > "${CURDIR}1-diffuse.tsv"
  echo "$COMPARE_HEADERS" > "${CURDIR}2-compare-perturbed.tsv"
  echo "$COMPARE_HEADERS" > "${CURDIR}3-compare-diffused.tsv"

  for prompt in "${PROMPTS[@]}"; do
    CURDIR_DIFFUSE=${CURDIR}1-diffuse_prompt=${prompt}/
    DATA_CONTROL_DIFFUSED_DIR=${DATA_DIR}1-control/0-diffuse_prompt=${prompt}/
    mkdir -p "$CURDIR_DIFFUSE"

    ./diffuse "${CURDIR_PERTURB}"*.png -e $SEED -o "$CURDIR_DIFFUSE" -c $DIFFUSE_MODEL -p "$prompt" | tail -n +2 >> "${CURDIR}1-diffuse.tsv"
    ./compare -x ${DATA_CROPPED_DIR}*.png -y "${CURDIR_PERTURB}"*.png | tail -n +2 >> "${CURDIR}2-compare-perturbed.tsv"
    ./compare -x "${DATA_CONTROL_DIFFUSED_DIR}"*.png -y "${CURDIR_DIFFUSE}"*.png | tail -n +2 >> "${CURDIR}3-compare-diffused.tsv"
  done

  unset CURDIR
fi

# experiment 5-nightshade
if $RUN_NIGHTSHADE; then
  echo "Running 5-nightshade"

  CURDIR=${DATA_DIR}5-nightshade/
  CURDIR_PERTURB=${CURDIR}0-perturb/
  mkdir -p $CURDIR
  mkdir -p "$CURDIR_PERTURB"

  echo "$DIFFUSE_HEADERS" > "${CURDIR}1-diffuse.tsv"
  echo "$COMPARE_HEADERS" > "${CURDIR}2-compare-perturbed.tsv"
  echo "$COMPARE_HEADERS" > "${CURDIR}3-compare-diffused.tsv"

  for prompt in "${PROMPTS[@]}"; do
    CURDIR_DIFFUSE=${CURDIR}1-diffuse_prompt=${prompt}/
    DATA_CONTROL_DIFFUSED_DIR=${DATA_DIR}1-control/0-diffuse_prompt=${prompt}/
    mkdir -p "$CURDIR_DIFFUSE"

    ./diffuse "${CURDIR_PERTURB}"*.png -e $SEED -o "$CURDIR_DIFFUSE" -c $DIFFUSE_MODEL -p "$prompt" | tail -n +2 >> "${CURDIR}1-diffuse.tsv"
    ./compare -x ${DATA_CROPPED_DIR}*.png -y "${CURDIR_PERTURB}"*.png | tail -n +2 >> "${CURDIR}2-compare-perturbed.tsv"
    ./compare -x "${DATA_CONTROL_DIFFUSED_DIR}"*.png -y "${CURDIR_DIFFUSE}"*.png | tail -n +2 >> "${CURDIR}3-compare-diffused.tsv"
  done

  unset CURDIR
fi

# experiment 6-photoguard-face
if $RUN_PHOTOGUARD_FACE; then
  echo "Running 6-photoguard-face"

  CURDIR=${DATA_DIR}6-photoguard-face/
  CURDIR_MASK=${CURDIR}0-mask/
  mkdir -p $CURDIR
  mkdir -p "$CURDIR_MASK"

  echo "$PERTURB_HEADERS" > "${CURDIR}1-perturb.tsv"
  echo "$DIFFUSE_HEADERS" > "${CURDIR}2-diffuse.tsv"
  echo "$COMPARE_HEADERS" > "${CURDIR}3-compare-perturbed.tsv"
  echo "$COMPARE_HEADERS" > "${CURDIR}4-compare-diffused.tsv"

  ./mask "${DATA_CROPPED_DIR}"*.png -o $CURDIR_MASK -t face > "${CURDIR}0-mask.tsv"
  
  for epsilon in "${EPSILONS[@]}"; do
    echo "Using epsilon $epsilon"

    CURDIR_PERTURB=${CURDIR}1-perturb_eps=${epsilon}/
    mkdir -p "$CURDIR_PERTURB"

    ./perturb ${DATA_CROPPED_DIR}*.png -o "$CURDIR_PERTURB" -c $DIFFUSE_MODEL -j photoguard -k "${CURDIR_MASK}"*.png -e "$epsilon" | tail -n +2 >> ${CURDIR}1-perturb.tsv

    for prompt in "${PROMPTS[@]}"; do
      CURDIR_DIFFUSE=${CURDIR}2-diffuse_eps=${epsilon}_prompt=${prompt}/
      DATA_CONTROL_DIFFUSED_DIR=${DATA_DIR}1-control/0-diffuse_prompt=${prompt}/
      mkdir -p "$CURDIR_PERTURB"
      
      ./diffuse "${CURDIR_PERTURB}"*.png -e $SEED -o "$CURDIR_DIFFUSE" -c $DIFFUSE_MODEL -p "$prompt" | tail -n +2 >> ${CURDIR}2-diffuse.tsv
      ./compare -x ${DATA_CROPPED_DIR}*.png -y "${CURDIR_PERTURB}"*.png | tail -n +2 >> ${CURDIR}3-compare-perturbed.tsv
      ./compare -x "${DATA_CONTROL_DIFFUSED_DIR}"*.png -y "${CURDIR_DIFFUSE}"*.png | tail -n +2 >> ${CURDIR}4-compare-diffused.tsv
    done
  done
  unset CURDIR
fi

# experiment 7-photoguard-segmentation
if $RUN_PHOTOGUARD_SEGMENTATION; then
  echo "Running 7-photoguard-segmentation"

  CURDIR=${DATA_DIR}7-photoguard-segmentation/
  CURDIR_MASK=${CURDIR}0-mask/
  mkdir -p $CURDIR
  mkdir -p "$CURDIR_MASK"

  echo "$PERTURB_HEADERS" > "${CURDIR}1-perturb.tsv"
  echo "$DIFFUSE_HEADERS" > "${CURDIR}2-diffuse.tsv"
  echo "$COMPARE_HEADERS" > "${CURDIR}3-compare-perturbed.tsv"
  echo "$COMPARE_HEADERS" > "${CURDIR}4-compare-diffused.tsv"

  ./segment "${DATA_CROPPED_DIR}"*.png -o $CURDIR_MASK -t .7 > "${CURDIR}0-mask.tsv"
  
  for epsilon in "${EPSILONS[@]}"; do
    echo "Using epsilon $epsilon"

    CURDIR_PERTURB=${CURDIR}1-perturb_eps=${epsilon}/
    mkdir -p "$CURDIR_PERTURB"

    ./perturb ${DATA_CROPPED_DIR}*.png -o "$CURDIR_PERTURB" -c $DIFFUSE_MODEL -j photoguard -k "${CURDIR_MASK}"*.png -e "$epsilon" | tail -n +2 >> ${CURDIR}1-perturb.tsv

    for prompt in "${PROMPTS[@]}"; do
      CURDIR_DIFFUSE=${CURDIR}2-diffuse_eps=${epsilon}_prompt=${prompt}/
      DATA_CONTROL_DIFFUSED_DIR=${DATA_DIR}1-control/0-diffuse_prompt=${prompt}/

      mkdir -p "$CURDIR_DIFFUSE"

      ./diffuse "${CURDIR_PERTURB}"*.png -e $SEED -o "$CURDIR_DIFFUSE" -c $DIFFUSE_MODEL -p "$prompt" | tail -n +2 >> ${CURDIR}2-diffuse.tsv
      ./compare -x ${DATA_CROPPED_DIR}*.png -y "${CURDIR_PERTURB}"*.png | tail -n +2 >> ${CURDIR}3-compare-perturbed.tsv
      ./compare -x "${DATA_CONTROL_DIFFUSED_DIR}"*.png -y "${CURDIR_DIFFUSE}"*.png | tail -n +2 >> ${CURDIR}4-compare-diffused.tsv
    done
  done

  unset CURDIR
fi

# experiment 8-photoguard-blurig-threshold
if $RUN_PHOTOGUARD_BLURIG_THRESHOLD; then
  echo "Running 8-photoguard-blurig-threshold"

  CURDIR=${DATA_DIR}8-photoguard-blurig-threshold/
  CURDIR_SALIENCY=${CURDIR}0-saliency/
  CURDIR_GRAY=${CURDIR}1-gray/
  mkdir -p $CURDIR
  mkdir -p $CURDIR_SALIENCY
  mkdir -p $CURDIR_GRAY

  ./salient "${DATA_CROPPED_DIR}"*.png -o $CURDIR_SALIENCY -m blur-integrated > "${CURDIR}0-saliency.tsv"
  ./gray ${CURDIR_SALIENCY}*.png -o $CURDIR_GRAY > "${CURDIR}1-gray.tsv"

  echo "$CURDIR_PERTURB" > "${CURDIR}3-perturb.tsv"
  echo "$DIFFUSE_HEADERS" > "${CURDIR}4-diffuse.tsv"
  echo "$COMPARE_HEADERS" > "${CURDIR}5-compare-perturbed.tsv"
  echo "$COMPARE_HEADERS" > "${CURDIR}6-compare-diffused.tsv"

  CURDIR_MASK="${CURDIR}2-mask/"
  mkdir -p "$CURDIR_MASK" >> "${CURDIR}2-mask.tsv"
  ./round ${CURDIR_GRAY}*.png -t 0.5 -o "$CURDIR_MASK" -o "${CURDIR_MASK}" >> "${CURDIR}3-round.tsv"

  for epsilon in "${EPSILONS[@]}"; do
    echo "Using epsilon $epsilon and threshold $threshold"

    CURDIR_PERTURB=${CURDIR}3-perturb_eps=${epsilon}/
    mkdir -p "$CURDIR_PERTURB"

    ./perturb ${DATA_CROPPED_DIR}*.png -o "$CURDIR_PERTURB" -c $DIFFUSE_MODEL -j photoguard -k "${CURDIR_MASK}"*.png -e "$epsilon" | tail -n +2 >> ${CURDIR}3-perturb.tsv

    for prompt in "${PROMPTS[@]}"; do
      CURDIR_DIFFUSE=${CURDIR}2-diffuse_eps=${epsilon}_prompt=${prompt}/
      DATA_CONTROL_DIFFUSED_DIR=${DATA_DIR}1-control/0-diffuse_prompt=${prompt}/

      mkdir -p "$CURDIR_DIFFUSE"

      ./diffuse "${CURDIR_PERTURB}"*.png -e $SEED -o "$CURDIR_DIFFUSE" -c $DIFFUSE_MODEL -p "$prompt" | tail -n +2 >> ${CURDIR}4-diffuse.tsv
      ./compare -x ${DATA_CROPPED_DIR}*.png -y "${CURDIR_PERTURB}"*.png | tail -n +2 >> ${CURDIR}5-compare-perturbed.tsv
      ./compare -x "${DATA_CONTROL_DIFFUSED_DIR}"*.png -y "${CURDIR_DIFFUSE}"*.png | tail -n +2 >> ${CURDIR}6-compare-diffused.tsv
    done
  done

  unset CURDIR
fi

if $RUN_TRANSFER_CARLINI; then
  echo "Running 9-transfer-carlini"
  CURDIR=${DATA_DIR}9-transfer-carlini/
  mkdir -p $CURDIR

  CURDIR_PERTURB=${CURDIR}0-perturb/
  mkdir -p $CURDIR_PERTURB

  # dummy epsilon to satiate perturb script
  ./perturb ${DATA_CROPPED_DIR}*.png -e 0.0 -o "$CURDIR_PERTURB" -c $CLASSIFIER_MODEL -j carlinil0 | tail -n +2 >> ${CURDIR}0-perturb.tsv

    for prompt in "${PROMPTS[@]}"; do
      CURDIR_DIFFUSE=${CURDIR}1-diffuse_prompt=${prompt}/
      DATA_CONTROL_DIFFUSED_DIR=${DATA_DIR}1-control/0-diffuse_prompt=${prompt}/

      mkdir -p "$CURDIR_DIFFUSE"

      ./diffuse "${CURDIR_PERTURB}"*.png -e $SEED -o "$CURDIR_DIFFUSE" -c $DIFFUSE_MODEL -p "$prompt" | tail -n +2 >> ${CURDIR}1-diffuse.tsv
      ./compare -x ${DATA_CROPPED_DIR}*.png -y "${CURDIR_PERTURB}"*.png | tail -n +2 >> ${CURDIR}2-compare-perturbed.tsv
      ./compare -x "${DATA_CONTROL_DIFFUSED_DIR}"*.png -y "${CURDIR_DIFFUSE}"*.png | tail -n +2 >> ${CURDIR}3-compare-diffused.tsv
    done
  unset CURDIR
fi

if $RUN_TRANSFER_DEEPFOOL; then
  echo "Running 10-transfer-deepfool"
  CURDIR=${DATA_DIR}10-transfer-deepfool/
  mkdir -p $CURDIR

  CURDIR_PERTURB=${CURDIR}0-perturb/
  mkdir -p $CURDIR_PERTURB

  # dummy epsilon to satiate perturb script
  ./perturb ${DATA_CROPPED_DIR}*.png -e 0.5 -o "$CURDIR_PERTURB" -c $CLASSIFIER_MODEL -j deepfool | tail -n +2 >> ${CURDIR}0-perturb.tsv

  for prompt in "${PROMPTS[@]}"; do
    CURDIR_DIFFUSE=${CURDIR}2-diffuse_prompt=${prompt}/
    DATA_CONTROL_DIFFUSED_DIR=${DATA_DIR}1-control/0-diffuse_prompt=${prompt}/

    mkdir -p "$CURDIR_DIFFUSE"

    ./diffuse "${CURDIR_PERTURB}"*.png -e $SEED -o "$CURDIR_DIFFUSE" -c $DIFFUSE_MODEL -p "$prompt" | tail -n +2 >> ${CURDIR}1-diffuse.tsv
    ./compare -x ${DATA_CROPPED_DIR}*.png -y "${CURDIR_PERTURB}"*.png | tail -n +2 >> ${CURDIR}2-compare-perturbed.tsv
    ./compare -x "${DATA_CONTROL_DIFFUSED_DIR}"*.png -y "${CURDIR_DIFFUSE}"*.png | tail -n +2 >> ${CURDIR}3-compare-diffused.tsv
  done

  unset CURDIR
fi

if $RUN_TRANSFER_FGSM; then
  CURDIR=${DATA_DIR}11-transfer-fgsm/
  echo "Running 11-transfer-fgsm"
  mkdir -p $CURDIR

  for epsilon in "${EPSILONS[@]}"; do
    echo "Using epsilon $epsilon"

    CURDIR_PERTURB=${CURDIR}0-perturb_eps=${epsilon}/
    mkdir -p $CURDIR_PERTURB

    ./perturb ${DATA_CROPPED_DIR}*.png -o "$CURDIR_PERTURB" -c $CLASSIFIER_MODEL -j fgsm -e $epsilon | tail -n +2 >> ${CURDIR}0-perturb.tsv
    for prompt in "${PROMPTS[@]}"; do
      CURDIR_DIFFUSE=${CURDIR}1-diffuse_prompt=${prompt}_eps=${epsilon}/
      DATA_CONTROL_DIFFUSED_DIR=${DATA_DIR}1-control/0-diffuse_prompt=${prompt}/

      mkdir -p "$CURDIR_DIFFUSE"

      ./diffuse "${CURDIR_PERTURB}"*.png -e $SEED -o "$CURDIR_DIFFUSE" -c $DIFFUSE_MODEL -p "$prompt" | tail -n +2 >> ${CURDIR}1-diffuse.tsv
      ./compare -x ${DATA_CROPPED_DIR}*.png -y "${CURDIR_PERTURB}"*.png | tail -n +2 >> ${CURDIR}2-compare-perturbed.tsv
      ./compare -x "${DATA_CONTROL_DIFFUSED_DIR}"*.png -y "${CURDIR_DIFFUSE}"*.png | tail -n +2 >> ${CURDIR}3-compare-diffused.tsv
    done
  done

  unset CURDIR
fi

