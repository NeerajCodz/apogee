import {
  AmbientLight, BoxGeometry, BufferGeometry, CylinderGeometry, DirectionalLight,
  Group, GridHelper, Line, LineBasicMaterial, Mesh, MeshBasicMaterial,
  MeshLambertMaterial, Scene, SphereGeometry, Vector3
} from 'three';

function mesh(group, geometry, color, x, y, z, flat = false) {
  const Material = flat ? MeshBasicMaterial : MeshLambertMaterial;
  const part = new Mesh(geometry, new Material({ color }));
  part.position.set(x, y, z);
  group.add(part);
  return part;
}

function stroke(group, points, color) {
  const shape = new BufferGeometry().setFromPoints(points);
  const line = new Line(shape, new LineBasicMaterial({ color }));
  group.add(line);
  return line;
}

function vehicle() {
  const model = new Group();
  const cylinder = (r, h, y, color) =>
    mesh(model, new CylinderGeometry(r, r, h, 32), color, 0, y, 0);

  // Body origin is the centre of mass. Stripes, struts and datum mark are visual.
  cylinder(0.25, 2, 0, 0xe1f0f5).name = 'rocket_body';
  cylinder(0.252, 0.15, 0.85, 0xff6330);
  cylinder(0.252, 0.22, -0.8, 0x375269);
  cylinder(0.252, 0.04, -0.62, 0xff6330);
  mesh(model, new BoxGeometry(0.012, 1.25, 0.07), 0xff6330, 0.249, 0.06, 0, true);
  for (const [x, z] of [[0.45, 0], [-0.45, 0], [0, -0.45], [0, 0.45]]) {
    const foot = new Vector3(x, -1.1, z);
    const mount = new Vector3(x / 2, -0.72, z / 2);
    const centre = foot.clone().lerp(mount, 0.5);
    const strut = mesh(model, new CylinderGeometry(0.032, 0.032, foot.distanceTo(mount), 8),
      0x7792a0, ...centre);
    strut.quaternion.setFromUnitVectors(new Vector3(0, 1, 0), foot.clone().sub(mount).normalize());
    mesh(model, new SphereGeometry(0.1, 12, 6), 0xff753c, ...foot).name = 'foot';
  }
  return model;
}

function platform() {
  const pad = new Group();
  const ground = new GridHelper(36, 36, 0x395563, 0x1c333f);
  // Use uniform line colors because the SVG renderer ignores vertex colors.
  ground.material.vertexColors = false;
  ground.material.color.setHex(0x1c333f);
  ground.position.y = -0.05;
  ground.renderOrder = -3;
  pad.add(ground);
  const top = mesh(pad, new BoxGeometry(10, 0.05, 10), 0x182d3c, 0, -0.025, 0, true);
  top.renderOrder = -2;
  top.name = 'pad';
  const grid = new GridHelper(10, 10, 0x476776, 0x254352);
  grid.material.vertexColors = false;
  grid.material.color.setHex(0x304e5c);
  grid.position.y = 0.002;
  grid.renderOrder = -1;
  pad.add(grid);

  for (const radius of [1, 1.1, 2.2]) {
    const ring = Array.from({ length: 97 }, (_, i) =>
      new Vector3(radius * Math.cos(i * Math.PI / 48), 0.005, radius * Math.sin(i * Math.PI / 48)));
    stroke(pad, ring, radius === 1 ? 0xff9456 : 0x648c99).renderOrder = -1;
  }
  for (let side = 0; side < 4; side++) {
    const corner = new Group();
    corner.rotation.y = side * Math.PI / 2;
    pad.add(corner);
    stroke(corner, [[3.7, 0.006, 4.8], [4.8, 0.006, 4.8], [4.8, 0.006, 3.7]]
      .map(p => new Vector3(...p)), 0x8aadb7).renderOrder = -1;
    for (let i = -2; i <= 2; i++) {
      mesh(corner, new BoxGeometry(0.28, 0.01, 0.06), 0xff8956,
        i * 0.42, 0.005, 4.75, true).renderOrder = -1;
    }
  }
  return pad;
}

function place(group, pose) {
  group.position.copy(pose.position);
  group.quaternion.copy(pose.rotation);
}

export function createScene() {
  const scene = new Scene();
  const rocket = vehicle();
  const pad = platform();
  const key = new DirectionalLight(0xfff7ea, 2.1);
  key.position.set(6, 9, 3);
  scene.add(rocket, pad, key, new AmbientLight(0xc5deff, 1.7));
  const trail = stroke(scene, [], 0x52e1c6);

  return {
    scene, rocket, pad,
    load(record) {
      place(pad, record.pad);
      trail.geometry.dispose();
      trail.geometry = new BufferGeometry().setFromPoints(record.frames.map(f => f.position));
      trail.visible = record.frames.length > 1;
    },
    show(frame) {
      place(rocket, frame);
    }
  };
}
