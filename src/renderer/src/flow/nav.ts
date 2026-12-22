// Moving between screens: the address is the route, so a screen is opened by setting it.
import { hrefOf, type Route } from './route'

export const go = (r: Route): void => {
  window.location.hash = hrefOf(r)
}
