#!/bin/sh
# Run the server as the owner of the mounted ~/.ssh, so ssh can read the keys whatever the host uid is.
set -e
uid=$(stat -c %u /home/sparkwatch/.ssh 2>/dev/null || echo 1000)
gid=$(stat -c %g /home/sparkwatch/.ssh 2>/dev/null || echo 1000)
if [ "$uid" = 0 ]; then uid=1000; gid=1000; fi
sed -i "s/^sparkwatch:x:[0-9]*:[0-9]*:/sparkwatch:x:$uid:$gid:/" /etc/passwd
chown "$uid:$gid" /home/sparkwatch
exec setpriv --reuid "$uid" --regid "$gid" --clear-groups "$@"
