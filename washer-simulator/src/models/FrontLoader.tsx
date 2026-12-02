import type { Simulator } from '../state/simulator'
import { Box, Cabinet, Face, Glass, Panel, Ring, Tub } from './parts'

export function FrontLoader({ state }: { state: Simulator }) {
  return <Cabinet state={state}>
    <Box size={[2.11, 2.52, .48]} at={[0, 1.39, -.75]} />
    {[-1, 1].map(side => <group key={side}>
      <Box size={[.17, 2.52, 1.86]} at={[side * .98, 1.39, -.015]} />
      {[.91, 1.36, 1.81].map(y => <Box key={y} size={[.014, .07, 1.4]} at={[side * 1.064, y, -.02]} color="#abb3bf" radius={.007} />)}
    </group>)}
    <Box size={[2.11, .15, 1.93]} at={[0, 2.62, -.025]} />
    <Box size={[2.08, .14, 1.86]} at={[0, .21, -.025]} />
    <Face width={2.1} height={2.47} hole={.695} cutout={-.18} position={[0, 1.39, .925]} />
    <Panel at={[0, 2.38, .965]} state={state} />
    <Box size={[.31, .17, .02]} at={[-.77, .35, .97]} color="#b4bbc5" radius={.025} />
    <group position={[0, 1.21, 1.005]} rotation={[Math.PI / 2, 0, 0]}>
      <Tub key={state.course} radius={.69} depth={.99} state={state} />
      <Ring radius={.728} thickness={.104} at={[0, .018, 0]} color="#292e36" />
      <Ring radius={.787} thickness={.027} at={[0, .087, 0]} color="#9eaab7" />
      <Ring radius={.642} thickness={.027} at={[0, .076, 0]} color="#546372" />
      <Glass radius={.641} at={[0, .036, 0]} />
      <Box size={[.078, .065, .26]} at={[.744, .09, 0]} color="#727e8c" radius={.028} />
    </group>
  </Cabinet>
}
