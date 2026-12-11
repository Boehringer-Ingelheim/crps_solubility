#!/bin/bash


# Function to kill all child processes
cleanup() {
    echo "Cleaning up..."
    pkill -P $$
    exit 1
}

# Trap signals
trap cleanup SIGINT SIGTERM


set -x
CV_FOLDS=5


# Cross-validation runs
for fold_idx in $(seq 0 $((CV_FOLDS - 1))); do
    version=$(echo "$1" | tr '/' '_')_${fold_idx}

    python src/trainer.py --config "$1/config" --trainer.max_epochs "$2" --trainer.default_root_dir "$1" --data.fold_idx ${fold_idx} --data.cv_folds $CV_FOLDS --trainer.logger.version "$version" > "$1/log_${fold_idx}.out" 2>&1
    
    # Cancel all runs if one is nan
    if [[ $? -ne 0 ]]; then
         echo nan > "$1/result_${fold_idx}"
         echo nan > "$1/result"
         exit 1
    fi
done

# Aggregate results
result=0
count=0
for fold_idx in $(seq 0 $((CV_FOLDS - 1))); do
    fold_result=$(cat "$1/result_${fold_idx}")
    if [[ $fold_result == "nan" ]]; then
        result="nan"
        break
    else
        result=$(echo "$result + $fold_result" | bc)
    fi
    count=$((count + 1))
done


if [[ $result != "nan" ]]; then
    result=$(echo "$result / $count" | bc)
fi

echo $result > "$1/result"

# Final run with test data
version=$(echo "$1" | tr '/' '_')_test
python src/trainer.py --config "$1/config" --trainer.max_epochs "$2" --trainer.default_root_dir "$1" --data.fold_idx $CV_FOLDS --data.cv_folds $CV_FOLDS --trainer.logger.version "$version" > "$1/log_test.out" 2>&1

exit 0

