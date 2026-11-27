#!/bin/bash

# First, make sure the image is available. Use a local hash to check whether the image has been updated since the last load. 

IMAGE_NAME="radix-container-amd64"
HASH_FILE=".${IMAGE_NAME}_hash"
ARCHIVE_FILE=""

if [ -f "${IMAGE_NAME}.tar.gz" ]; then
    ARCHIVE_FILE="${IMAGE_NAME}.tar.gz"
elif [ -f "${IMAGE_NAME}.tar" ]; then
    ARCHIVE_FILE="${IMAGE_NAME}.tar"
fi

if [ -n "$ARCHIVE_FILE" ]; then
    echo "Archive found. Checking hash..."
    CURRENT_HASH=$(sha256sum "$ARCHIVE_FILE" | awk '{ print $1 }')

    if [ -f "$HASH_FILE" ]; then
        CACHED_HASH=$(cat "$HASH_FILE")
    else
        CACHED_HASH=""
    fi

    # Load the image if the hash differs OR if the image is not in the local registry
    if [ "$CURRENT_HASH" != "$CACHED_HASH" ] || ! docker image inspect "$IMAGE_NAME" >/dev/null 2>&1; then
       echo "Update detected or image missing. Loading '$ARCHIVE_FILE'..."

    	# Remove the old image to free up space (errors are hidden if it doesn't exist yet)
    	docker rmi -f "$IMAGE_NAME" >/dev/null 2>&1

	# Load the new image
	docker load -i "$ARCHIVE_FILE" || exit 1
    	docker image prune -f >/dev/null 2>&1

	echo "$CURRENT_HASH" > "$HASH_FILE"
    else
        echo "Archive unchanged. Using existing local image."
    fi
else
    # No archive found, check if image exists locally
    if ! docker image inspect "$IMAGE_NAME" >/dev/null 2>&1; then
        echo "Error: No archive found, and image '$IMAGE_NAME' is not loaded locally."
        exit 1
    fi
    echo "No archive found. Using existing local image '$IMAGE_NAME'."
fi

# Second, detect Podman vs Docker so the container inherits the host user's exact UID, GID, and supplementary groups
USER_ARGS="--user $(id -u):$(id -g)"
REPLACE_ARG=""

if docker --version 2>&1 | grep -qi podman; then
    REPLACE_ARG="--replace"
    if [ "$(id -u)" -ne 0 ]; then
        USER_ARGS="--userns=keep-id $USER_ARGS --group-add keep-groups"
    fi
else
    PRIMARY_GID="$(id -g)"
    for gid in $(id -G); do
        if [ "$gid" != "$PRIMARY_GID" ]; then
            USER_ARGS="$USER_ARGS --group-add $gid"
        fi
    done
fi

# Make sure there is read/write access in our intended mount folder (experiments), and fail gracefully if not
HOST_DIR="$HOME/experiments"
CONTAINER_DIR="/experiments"

if ! docker run --rm $USER_ARGS --entrypoint bash -v "$HOST_DIR:$CONTAINER_DIR" "$IMAGE_NAME" -c "touch $CONTAINER_DIR/.rw_test && rm $CONTAINER_DIR/.rw_test" 2>/dev/null; then
    echo "ERROR: The Docker container lacks read/write access to $HOST_DIR."
    echo "To fix this, run the following command on your host machine:"
    echo "  chmod -R a+rwX $HOST_DIR"
    exit 1
fi

# Start the container in the background and run the notebook
# --rm deletes the container after it finishes (and --replace / docker rm replaces any old container)
# -d detaches the container
# --name sets a fixed/consistent container name
# $USER_ARGS maps the host user and supplementary groups so we preserve read/write access
# -v virtually mounts the experiments directory within the container
# -p does the port re-direct, necessary for the jupyter notebook

if [ -z "$REPLACE_ARG" ]; then
    docker rm -f radix-notebook >/dev/null 2>&1
fi

docker run --rm $REPLACE_ARG -d --name radix-notebook $USER_ARGS -v "$HOST_DIR:/experiments" -p 8888:8888 "$IMAGE_NAME" -c "pixi run notebook"

# Wait a few seconds for the Jupyter server to initialise
while ! curl -s http://127.0.0.1:8888 > /dev/null; do
	sleep 1
done

# Open the browser on the host machine
xdg-open "http://127.0.0.1:8888"
