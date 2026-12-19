#!/bin/sh
#
# Chuyen log huan luyen (stdout cua build/train_cifar10) thanh CSV metric
# theo tung epoch.
#
# Trong repo nay khong co validation split rieng: sau moi epoch chuong trinh
# danh gia tren train split va test split (xem docs/training_pipeline.md).
# Vi vay cot val_* o day chinh la test_* trong log, duoc dat ten "val_*" cho
# dung muc dich theo doi validation.
#
# Cach dung:
#   ./scripts/log_to_csv.sh [log_file] [output_csv]
#   ./scripts/log_to_csv.sh                       # log -> runs/validation_metrics.csv
#   ./scripts/log_to_csv.sh log /tmp/metrics.csv
#
# Log co the chua nhieu lan chay hoac lan chay bi ^C giua chung; script chi lay
# dong "Epoch ..." hop le, giu lan xuat hien cuoi cung cua moi epoch va xuat
# theo thu tu tang dan.

set -eu

# Locale co the dung dau phay thap phan (vi_VN); CSV bat buoc dung dau cham.
LC_ALL=C
export LC_ALL

input=${1:-log}
output=${2:-runs/validation_metrics.csv}

if [ ! -f "$input" ]; then
    printf 'Khong tim thay file log: %s\n' "$input" >&2
    exit 1
fi

mkdir -p "$(dirname "$output")"

awk '
# Chi lay dong tong ket epoch. Dong log tung batch cung bat dau bang
# "Epoch N/M - " nhung khong co truong "updates: ", nen phai loc them.
/^Epoch [0-9]+\/[0-9]+ - / && / - updates: / {
    n = split($0, part, " - ")
    if (n < 5) {
        next
    }

    split(part[1], header, /[ \/]/)
    epoch = header[2] + 0
    total = header[3] + 0

    for (i = 2; i <= n; ++i) {
        colon = index(part[i], ": ")
        if (colon == 0) {
            continue
        }
        key = substr(part[i], 1, colon - 1)
        value = substr(part[i], colon + 2)
        sub(/\r$/, "", value)
        sub(/%$/, "", value)
        sub(/ s$/, "", value)
        field[epoch, key] = value + 0
    }

    seen[epoch] = 1
    if (epoch > last_epoch) {
        last_epoch = epoch
    }
    if (total > epochs_total) {
        epochs_total = total
    }
}

END {
    print "epoch,epochs,train_loss,train_accuracy,train_precision," \
          "train_recall,train_f1,val_loss,val_accuracy,val_precision," \
          "val_recall,val_f1,updates,failed,epoch_seconds," \
          "train_updates_per_second"

    for (e = 1; e <= last_epoch; ++e) {
        if (!(e in seen)) {
            continue
        }
        printf "%d,%d,%.6f,%.2f,%.2f,%.2f,%.2f,%.6f,%.2f,%.2f,%.2f,%.2f,%.0f,%.0f,%.6f,%.2f\n",
            e,
            epochs_total,
            field[e, "train loss"],
            field[e, "train accuracy"],
            field[e, "train precision"],
            field[e, "train recall"],
            field[e, "train f1"],
            field[e, "test loss"],
            field[e, "test accuracy"],
            field[e, "test precision"],
            field[e, "test recall"],
            field[e, "test f1"],
            field[e, "updates"],
            field[e, "failed"],
            field[e, "time"],
            field[e, "train updates/s"]
    }
}
' "$input" > "$output"

awk -F, '
NR == 1 {
    next
}
{
    epoch = $1
    train_acc = $4
    val_loss = $8
    val_acc = $9
    val_f1 = $12

    if (rows == 0) {
        first_train_acc = train_acc
    }
    if (rows == 0 || val_acc > best_acc) {
        best_acc = val_acc
        best_acc_epoch = epoch
    }
    if (rows == 0 || val_f1 > best_f1) {
        best_f1 = val_f1
        best_f1_epoch = epoch
    }
    if (rows == 0 || val_loss < best_loss) {
        best_loss = val_loss
        best_loss_epoch = epoch
    }
    last_epoch = epoch
    last_train_acc = train_acc
    last_val_acc = val_acc
    last_val_loss = val_loss
    ++rows
}
END {
    if (rows == 0) {
        printf "Khong tim thay dong epoch nao trong log.\n" > "/dev/stderr"
        exit 1
    }

    printf "Da ghi %s (%d epoch)\n", "'"$output"'", rows
    printf "  val_accuracy tot nhat : %.2f%% (epoch %d)\n", best_acc, best_acc_epoch
    printf "  val_f1 tot nhat       : %.2f%% (epoch %d)\n", best_f1, best_f1_epoch
    printf "  val_loss nho nhat     : %.4f (epoch %d)\n", best_loss, best_loss_epoch
    printf "  epoch cuoi (%d)      : train_acc %.2f%% | val_acc %.2f%% | gap %.2f diem | val_loss %.4f\n",
        last_epoch, last_train_acc, last_val_acc,
        last_train_acc - last_val_acc, last_val_loss
}
' "$output"

printf "  cot val_* = test split trong log (repo khong co validation split rieng)\n"
