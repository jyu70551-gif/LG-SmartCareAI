import { type ReactNode, useEffect, useMemo, useRef } from 'react'
import { RoundedBox } from '@react-three/drei'
import { useFrame } from '@react-three/fiber'
import { CanvasTexture, DoubleSide, Group, MathUtils, Path, RepeatWrapping, Shape, SphereGeometry, SRGBColorSpace } from 'three'
import { courses, displayErrorCode, formatTime, type Simulator } from '../state/simulator'

type Vec = [number, number, number]
export const enamel = '#d2d6dc'
export const graphite = '#222832'

export function Box({ size, at, color = enamel, radius = .055, metal = .45 }: {
  size: Vec; at: Vec; color?: string; radius?: number; metal?: number
}) {
  return <RoundedBox args={size} position={at} radius={radius} smoothness={4}>
    <meshStandardMaterial color={color} metalness={metal} roughness={.29} />
  </RoundedBox>
}

export function Face({ width, height, hole, cutout, position, rotation, color = enamel }: {
  width: number; height: number; hole: number; cutout: number; position: Vec; rotation?: Vec; color?: string
}) {
  const shape = useMemo(() => {
    const x = width / 2, y = height / 2, r = .095
    const outline = new Shape()
    outline.moveTo(-x + r, -y)
    outline.lineTo(x - r, -y)
    outline.quadraticCurveTo(x, -y, x, -y + r)
    outline.lineTo(x, y - r)
    outline.quadraticCurveTo(x, y, x - r, y)
    outline.lineTo(-x + r, y)
    outline.quadraticCurveTo(-x, y, -x, y - r)
    outline.lineTo(-x, -y + r)
    outline.quadraticCurveTo(-x, -y, -x + r, -y)
    const opening = new Path()
    opening.absarc(0, cutout, hole, 0, Math.PI * 2, true)
    outline.holes.push(opening)
    return outline
  }, [width, height, hole, cutout])
  return <mesh position={position} rotation={rotation}>
    <extrudeGeometry args={[shape, { depth: .025, bevelSize: .018, bevelThickness: .018, bevelSegments: 3, curveSegments: 48 }]} />
    <meshStandardMaterial color={color} metalness={.5} roughness={.29} />
  </mesh>
}

export function Ring({ radius, thickness, at, color }: {
  radius: number; thickness: number; at: Vec; color: string
}) {
  return <mesh position={at} rotation={[-Math.PI / 2, 0, 0]}>
    <torusGeometry args={[radius, thickness, 16, 96]} />
    <meshStandardMaterial color={color} metalness={.74} roughness={.25} />
  </mesh>
}

export function Glass({ radius, at }: { radius: number; at: Vec }) {
  return <mesh position={at} scale={[1, .13, 1]} renderOrder={3}>
    <sphereGeometry args={[radius, 64, 32, 0, Math.PI * 2, 0, Math.PI / 2]} />
    <meshPhysicalMaterial color="#6688a2" transparent opacity={.22} depthWrite={false}
      roughness={.17} metalness={.2} clearcoat={1} clearcoatRoughness={.12} side={DoubleSide} />
  </mesh>
}

const fabrics = ['#b84458', '#799aba', '#ded9d1', '#425c82', '#adbec9', '#b3777a', '#dedede']

function Laundry({ radius, depth, vertical }: { radius: number; depth: number; vertical: boolean }) {
  const geometry = useMemo(() => {
    const cloth = new SphereGeometry(1, 30, 20)
    const vertices = cloth.attributes.position
    for (let i = 0; i < vertices.count; i++) {
      const x = vertices.getX(i), y = vertices.getY(i), z = vertices.getZ(i)
      const fold = 1 + .16 * Math.sin(9 * x + 4 * z) * Math.sin(7 * z - 3 * y) + .09 * Math.cos(13 * y + 5 * z)
      vertices.setXYZ(i, x * fold, y * fold, z * fold)
    }
    cloth.computeVertexNormals()
    return cloth
  }, [])
  useEffect(() => () => geometry.dispose(), [geometry])
  return fabrics.map((color, index) => {
    const angle = index * 2.4
    const x = Math.cos(angle) * radius * .47
    const z = Math.sin(angle) * radius * (vertical ? .47 : .23) + (vertical ? 0 : radius * .36)
    return <mesh key={color} geometry={geometry}
      position={[x, -depth * (.3 + (index % 3) * .25), z]}
      rotation={[index * .58, angle, index * .88]} scale={[.29, .14, .23]}>
      <meshPhysicalMaterial color={color} roughness={.93} sheen={.65} sheenColor="#e0d4d6" />
    </mesh>
  })
}

export function Tub({ radius, depth, state }: { radius: number; depth: number; state: Simulator }) {
  const rotor = useRef<Group>(null)
  const motion = useRef({ velocity: 0, activeTime: 0 })
  const liner = useMemo(() => {
    const canvas = document.createElement('canvas')
    canvas.width = canvas.height = 64
    const context = canvas.getContext('2d')!
    const gradient = context.createLinearGradient(0, 0, 64, 64)
    gradient.addColorStop(0, '#a2adb6')
    gradient.addColorStop(.5, '#d8dce0')
    gradient.addColorStop(1, '#a2adb6')
    context.fillStyle = gradient
    context.fillRect(0, 0, 64, 64)
    for (const [x, y] of [[16, 16], [48, 16], [0, 48], [32, 48], [64, 48]]) {
      context.beginPath()
      context.arc(x, y, 4.7, 0, Math.PI * 2)
      context.fillStyle = '#53606c'
      context.fill()
      context.beginPath()
      context.arc(x, y - 1, 3.4, 0, Math.PI * 2)
      context.fillStyle = '#232933'
      context.fill()
    }
    const texture = new CanvasTexture(canvas)
    texture.colorSpace = SRGBColorSpace
    texture.wrapS = texture.wrapT = RepeatWrapping
    texture.repeat.set(18, state.washer === 'top' ? 6 : 4)
    texture.anisotropy = 4
    return texture
  }, [state.washer])
  useEffect(() => () => liner.dispose(), [liner])
  useFrame((_, frameDelta) => {
    const delta = Math.min(frameDelta, .06)
    const running = state.phase === 'running'
    const current = motion.current
    if (running) current.activeTime += delta
    const direction = state.course === 'wash' && Math.floor(current.activeTime / 2.8) % 2 === 1 ? -1 : 1
    current.velocity = MathUtils.damp(current.velocity, running ? courses[state.course].speed * direction : 0, running ? 2.4 : 4, delta)
    if (rotor.current) rotor.current.rotation.y = (rotor.current.rotation.y + current.velocity * delta) % (2 * Math.PI)
  })
  return <group ref={rotor}>
    <mesh position={[0, -depth / 2, 0]}>
      <cylinderGeometry args={[radius, radius * .96, depth, 80, 1, true]} />
      <meshStandardMaterial map={liner} metalness={.64} roughness={.36} side={DoubleSide} />
    </mesh>
    <mesh position={[0, -depth, 0]}>
      <cylinderGeometry args={[radius * .97, radius * .97, .04, 72]} />
      <meshStandardMaterial color="#929ca8" metalness={.69} roughness={.36} />
    </mesh>
    <Ring at={[0, -depth + .028, 0]} radius={radius * .53} thickness={.016} color="#bac6cf" />
    {[0, 1, 2].map(index => <group key={index} rotation={[0, index * 2 * Math.PI / 3, 0]}>
      {state.washer === 'top'
        ? <Box size={[.15, .05, radius * .62]} at={[0, -depth + .035, radius * .42]} color="#bfc7cf" radius={.02} />
        : <Box size={[.11, depth * .84, .11]} at={[0, -depth / 2, radius * .92]} color="#c6d0d8" />}
    </group>)}
    <Laundry radius={radius} depth={depth} vertical={state.washer === 'top'} />
  </group>
}

export function Panel({ at, state, top = false }: { at: Vec; state: Simulator; top?: boolean }) {
  const seconds = Math.ceil(state.remainingMs / 1000)
  const texture = useMemo(() => {
    const canvas = document.createElement('canvas')
    canvas.width = 1024
    canvas.height = 256
    const ctx = canvas.getContext('2d')!
    ctx.fillStyle = '#171c24'
    ctx.fillRect(0, 0, 1024, 256)
    ctx.fillStyle = '#f5f5f7'
    ctx.font = 'bold 41px Arial'
    ctx.fillText(top ? 'TONGDORI' : 'TROMM', 40, 74)
    ctx.font = '24px Arial'
    ctx.fillStyle = '#9ca9b8'
    ctx.fillText('SMARTCARE AI', 40, 115)
    ctx.fillStyle = '#10151d'
    ctx.fillRect(537, 38, 295, 160)
    ctx.fillStyle = state.condition === 'normal' ? '#86e5ff' : '#ff859e'
    ctx.font = 'bold 78px monospace'
    ctx.fillText(displayErrorCode(state.condition) || formatTime(seconds), 562, 131)
    ctx.font = '25px Arial'
    ctx.fillText(state.condition === 'abnormal' ? 'DEMO ERROR' : state.phase === 'running' ? 'RUNNING' : state.phase === 'done' ? 'COMPLETE' : 'STANDBY', 565, 171)
    const result = new CanvasTexture(canvas)
    result.colorSpace = SRGBColorSpace
    return result
  }, [seconds, state.condition, state.phase, top])
  useEffect(() => () => texture.dispose(), [texture])
  return <group position={at} rotation={top ? [-.37, 0, 0] : undefined}>
    <Box size={[2.05, .46, .10]} at={[0, 0, 0]} color={graphite} metal={.35} />
    <mesh position={[0, 0, .053]}>
      <planeGeometry args={[2, .409]} />
      <meshBasicMaterial map={texture} toneMapped={false} />
    </mesh>
    <group position={[-.27, 0, .093]} rotation={[Math.PI / 2, 0, 0]}>
      <mesh>
        <cylinderGeometry args={[.149, .151, .085, 48]} />
        <meshStandardMaterial color="#adb9c4" metalness={.85} roughness={.24} />
      </mesh>
      <Box size={[.019, .005, .055]} at={[0, -.044, .082]} color="#b4123e" radius={.002} />
    </group>
    {[.76, .9].map(x => <Box key={x} size={[.077, .078, .03]} at={[x, -.015, .063]} color="#56606c" radius={.016} />)}
  </group>
}

export function Cabinet({ children, state }: { children: ReactNode; state: Simulator }) {
  const body = useRef<Group>(null)
  const vibration = useRef(0)
  useFrame(({ clock }, delta) => {
    vibration.current = MathUtils.damp(vibration.current, state.phase === 'running' && state.course === 'spin' ? .013 : 0, 5, delta)
    if (!body.current) return
    body.current.position.x = Math.sin(clock.elapsedTime * 54) * vibration.current
    body.current.rotation.z = Math.cos(clock.elapsedTime * 45) * vibration.current * .32
  })
  return <group ref={body}>
    {[-.8, .8].flatMap(x => [-.76, .76].map(z =>
      <Box key={x + ':' + z} size={[.25, .14, .26]} at={[x, .078, z]} color={graphite} radius={.037} />))}
    {children}
  </group>
}
