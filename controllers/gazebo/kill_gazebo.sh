#!/bin/bash

pkill -9 -f gzserver
pkill -9 -f gzclient
pkill -9 -f rosmaster
pkill -9 -f roslaunch
pkill -9 -f rosout
sleep 1
echo "[kill_gaz] done"
